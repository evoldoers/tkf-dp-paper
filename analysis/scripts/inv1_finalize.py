"""Parse inv1.log to recover the per-BM data, run BB50004 standalone,
then write the final msa_diff_bali3.csv.

The previous inv1 run got 7/8 BMs done before an LLVM/memory crash on
BB50004. This script:
  1. Parses inv1.log into rows for the completed BMs.
  2. Runs BB50004 alone to add the 8th row.
  3. Writes analysis/msa_diff_bali3.csv.
"""
from __future__ import annotations

import contextlib
import csv
import io
import os
import re
import sys
import time
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import jax
jax.config.update("jax_enable_x64", True)
import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "experiments"))

TKFMIXDOM_ROOT = Path.home() / "tkf-mixdom" / "python"
sys.path.insert(0, str(TKFMIXDOM_ROOT))

from tkfmixdom.jax.evaluate.metrics import sp_score, tc_score                     # noqa
from tkfmixdom.jax.util.io import AA_TO_INT, INT_TO_AA, read_fasta                 # noqa
from tkfmixdom.jax.tree.fsa_anneal import (                                        # noqa
    compute_pairwise_posteriors, sequence_annealing, select_pairs_full,
)
from tkfmixdom.jax.core.protein import rate_matrix_lg                              # noqa

from test_balibase_postprocess import load_minimal_state, _msa_from_col_assignments  # noqa
from tkfdp.coupled_annealing import (                                              # noqa
    coupled_sequence_annealing, build_boost_state,
)


LOG_PATH = REPO / "analysis" / "inv1.log"
ARTIFACTS_DIR = REPO / "analysis" / "artifacts_inv1"
OUT_CSV = REPO / "analysis" / "msa_diff_bali3.csv"
BALI_ROOT = Path.home() / "bio-datasets" / "data" / "balibase" / "bench1.0" / "bali3"
CHKPT = REPO / "results" / "exp2_v2_K4_top1000_tsb_emwarm" / "_best_chkpt"


def parse_log(path: Path) -> dict:
    """Parse the inv1.log into per-BM dicts."""
    text = path.read_text()
    blocks = re.split(r"=== (BB\d+): n_seqs=(\d+), total_L=(\d+) ===", text)
    rows = {}
    # blocks: ['<preamble>', BM, n, L, body, BM2, n2, L2, body2, ...]
    for i in range(1, len(blocks), 4):
        bm = blocks[i]
        n_seqs = int(blocks[i + 1])
        total_L = int(blocks[i + 2])
        body = blocks[i + 3]
        # Extract metrics.
        d = {"bm": bm, "n_seqs": n_seqs, "total_L": total_L}
        m = re.search(r"baseline_fsa: SP=([\d.]+) TC=([\d.]+) t=([\d.]+)s", body)
        if m:
            d["sp_baseline"] = float(m.group(1))
            d["tc_baseline"] = float(m.group(2))
            d["t_baseline_s"] = float(m.group(3))
        m = re.search(r"tkfdp_coupled \(A\): SP=([\d.]+) TC=([\d.]+) t=([\d.]+)s "
                      r"merged=(\d+) coupled=(\d+) demoted=(\d+)", body)
        if m:
            d["sp_coupledA"] = float(m.group(1))
            d["tc_coupledA"] = float(m.group(2))
            d["t_coupledA_s"] = float(m.group(3))
            d["n_merged_A"] = int(m.group(4))
            d["n_coupled_committed_A"] = int(m.group(5))
            d["n_demoted_A"] = int(m.group(6))
        m = re.search(r"tkfdp_coupled_b \(B\): SP=([\d.]+) TC=([\d.]+) t=([\d.]+)s "
                      r"merged=(\d+) coupled=(\d+) demoted=(\d+)", body)
        if m:
            d["sp_coupledB"] = float(m.group(1))
            d["tc_coupledB"] = float(m.group(2))
            d["t_coupledB_s"] = float(m.group(3))
            d["n_merged_B"] = int(m.group(4))
            d["n_coupled_committed_B"] = int(m.group(5))
            d["n_demoted_B"] = int(m.group(6))
        m = re.search(r"Jaccard\(base, A\)=([\d.]+)\s+Jaccard\(base, B\)=([\d.]+)\s+"
                      r"Jaccard\(A, B\)=([\d.]+)", body)
        if m:
            d["jaccard_base_A"] = float(m.group(1))
            d["jaccard_base_B"] = float(m.group(2))
            d["jaccard_A_B"] = float(m.group(3))
        m = re.search(r"\|pair-sets\|: base=(\d+) A=(\d+) B=(\d+)", body)
        if m:
            d["n_pairs_base"] = int(m.group(1))
            d["n_pairs_A"] = int(m.group(2))
            d["n_pairs_B"] = int(m.group(3))
        m = re.search(r"\|base ∆ A\|=(\d+) \(added=(\d+) removed=(\d+)\)", body)
        if m:
            d["n_added_A"] = int(m.group(2))
            d["n_removed_A"] = int(m.group(3))
        m = re.search(r"\|base ∆ B\|=(\d+) \(added=(\d+) removed=(\d+)\)", body)
        if m:
            d["n_added_B"] = int(m.group(2))
            d["n_removed_B"] = int(m.group(3))
        if "sp_baseline" in d and "sp_coupledA" in d and "jaccard_base_A" in d:
            d["sp_diff_A"] = d["sp_coupledA"] - d["sp_baseline"]
            d["sp_diff_B"] = d["sp_coupledB"] - d["sp_baseline"]
            rows[bm] = d
    return rows


_MERGE_RE = re.compile(
    r"merged\s+(\d+)\s+edges\s*\((\d+)\s+as part of a coupled pair,\s*(\d+)\s+demoted\)"
)


def parse_verbose(text):
    m = _MERGE_RE.search(text)
    if not m:
        return None, None, None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def load_seqs(path):
    out = {}
    for name, seq in read_fasta(str(path)):
        clean = "".join(c for c in seq if c.isalpha())
        out[name] = np.array([AA_TO_INT.get(c.upper(), 20) for c in clean],
                             dtype=np.int32)
    return out


def load_ref(path):
    msa = {}
    for name, seq in read_fasta(str(path)):
        L = len(seq)
        row = np.full(L, -1, dtype=np.int32)
        for k, c in enumerate(seq):
            if c == '.' or c == '-':
                row[k] = -1
            else:
                row[k] = AA_TO_INT.get(c.upper(), 20)
        msa[name] = row
    return msa


def msa_pairs(msa, names):
    per_row_idx = {}
    for n in names:
        row = msa[n]
        idx = np.full(len(row), -1, dtype=np.int32)
        cnt = 0
        for k, v in enumerate(row):
            if v >= 0:
                idx[k] = cnt
                cnt += 1
        per_row_idx[n] = idx
    n_seq = len(names)
    pairs = set()
    Lcol = len(msa[names[0]])
    for ia in range(n_seq):
        for ib in range(ia + 1, n_seq):
            a = names[ia]; b = names[ib]
            ra = per_row_idx[a]; rb = per_row_idx[b]
            for col in range(Lcol):
                if ra[col] >= 0 and rb[col] >= 0:
                    pairs.add((a, b, int(ra[col]), int(rb[col])))
    return pairs


def jaccard(set_a, set_b):
    if not set_a and not set_b:
        return 1.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / max(union, 1)


def write_msa_fasta(path, msa, names):
    with open(path, "w") as f:
        for n in names:
            row = msa[n]
            s = "".join("-" if v < 0 else INT_TO_AA.get(int(v), "X") for v in row)
            f.write(f">{n}\n{s}\n")


def run_bm(bm: str, state) -> dict:
    """Run all 3 methods for a single BM. Used for BB50004."""
    in_path = BALI_ROOT / "in" / bm
    ref_path = BALI_ROOT / "ref" / bm
    seqs = load_seqs(in_path)
    ref = load_ref(ref_path)
    names = list(seqs.keys())
    n = len(seqs)
    total_L = sum(len(v) for v in seqs.values())
    print(f"\n=== {bm}: n_seqs={n}, total_L={total_L} ===", flush=True)

    Q_lg, pi_lg = rate_matrix_lg()
    pairs = select_pairs_full(n)
    print(f"  Computing pairwise posteriors ({len(pairs)} pairs)...", flush=True)
    t0 = time.time()
    pair_post, pair_taus = compute_pairwise_posteriors(
        seqs, pairs, model='tkf92', Q=Q_lg, pi=pi_lg)
    print(f"  pair_post done in {time.time() - t0:.1f}s", flush=True)

    seqs_int = [np.asarray(seqs[nm]) for nm in names]
    pair_post_np = {k: np.asarray(v) for k, v in pair_post.items()}
    t1 = time.time()
    boost_states = build_boost_state(pair_post_np, pair_taus, seqs_int, state)
    print(f"  boost_states done in {time.time() - t1:.1f}s", flush=True)

    # baseline.
    t1 = time.time()
    seq_lens = [len(seqs[k]) for k in seqs]
    col_assignments, msa_length = sequence_annealing(
        n, seq_lens, dict(pair_post), n_iterations=5, verbose=False)
    msa_base = _msa_from_col_assignments(seqs, names, col_assignments, msa_length)
    sp_base = float(sp_score(msa_base, ref))
    tc_base = float(tc_score(msa_base, ref))
    t_base = time.time() - t1
    print(f"  baseline_fsa: SP={sp_base:.4f} TC={tc_base:.4f} t={t_base:.1f}s",
          flush=True)

    # Coupled A.
    t1 = time.time()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        col_a, ml_a = coupled_sequence_annealing(
            n, seq_lens, pair_post_np, boost_states=boost_states,
            n_iterations=5, q_min=0.1, mu_min=0.1,
            max_pairs_per_anchor=32, scoring_mode="log_M",
            prior_coup=0.01, lambda_pair=1.0, verbose=True)
    msa_A = _msa_from_col_assignments(seqs, names, col_a, ml_a)
    sp_A = float(sp_score(msa_A, ref))
    tc_A = float(tc_score(msa_A, ref))
    t_A = time.time() - t1
    n_m_A, n_c_A, n_d_A = parse_verbose(buf.getvalue())
    print(f"  tkfdp_coupled (A): SP={sp_A:.4f} TC={tc_A:.4f} t={t_A:.1f}s "
          f"merged={n_m_A} coupled={n_c_A} demoted={n_d_A}", flush=True)

    # Coupled B.
    t1 = time.time()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        col_b, ml_b = coupled_sequence_annealing(
            n, seq_lens, pair_post_np, boost_states=boost_states,
            n_iterations=5, q_min=0.1, mu_min=0.1,
            max_pairs_per_anchor=32, scoring_mode="posterior",
            prior_coup=0.01, lambda_pair=1.0, verbose=True)
    msa_B = _msa_from_col_assignments(seqs, names, col_b, ml_b)
    sp_B = float(sp_score(msa_B, ref))
    tc_B = float(tc_score(msa_B, ref))
    t_B = time.time() - t1
    n_m_B, n_c_B, n_d_B = parse_verbose(buf.getvalue())
    print(f"  tkfdp_coupled_b (B): SP={sp_B:.4f} TC={tc_B:.4f} t={t_B:.1f}s "
          f"merged={n_m_B} coupled={n_c_B} demoted={n_d_B}", flush=True)

    ps_base = msa_pairs(msa_base, names)
    ps_A = msa_pairs(msa_A, names)
    ps_B = msa_pairs(msa_B, names)
    j_A = jaccard(ps_base, ps_A)
    j_B = jaccard(ps_base, ps_B)
    j_AB = jaccard(ps_A, ps_B)
    print(f"  Jaccard(base, A)={j_A:.4f}  Jaccard(base, B)={j_B:.4f}  "
          f"Jaccard(A, B)={j_AB:.4f}", flush=True)

    write_msa_fasta(ARTIFACTS_DIR / f"{bm}_baseline.fa", msa_base, names)
    write_msa_fasta(ARTIFACTS_DIR / f"{bm}_coupled_A.fa", msa_A, names)
    write_msa_fasta(ARTIFACTS_DIR / f"{bm}_coupled_B.fa", msa_B, names)

    return dict(
        bm=bm, n_seqs=n, total_L=total_L,
        sp_baseline=sp_base, tc_baseline=tc_base,
        sp_coupledA=sp_A, tc_coupledA=tc_A,
        sp_coupledB=sp_B, tc_coupledB=tc_B,
        sp_diff_A=sp_A - sp_base, sp_diff_B=sp_B - sp_base,
        jaccard_base_A=j_A, jaccard_base_B=j_B, jaccard_A_B=j_AB,
        n_pairs_base=len(ps_base), n_pairs_A=len(ps_A), n_pairs_B=len(ps_B),
        n_added_A=len(ps_A - ps_base), n_removed_A=len(ps_base - ps_A),
        n_added_B=len(ps_B - ps_base), n_removed_B=len(ps_base - ps_B),
        n_merged_A=n_m_A, n_coupled_committed_A=n_c_A, n_demoted_A=n_d_A,
        n_merged_B=n_m_B, n_coupled_committed_B=n_c_B, n_demoted_B=n_d_B,
        t_baseline_s=t_base, t_coupledA_s=t_A, t_coupledB_s=t_B,
    )


def main():
    parsed = parse_log(LOG_PATH)
    print(f"Parsed {len(parsed)} BMs from log: {sorted(parsed.keys())}",
          flush=True)

    # Run BB50004 if missing.
    rows = list(parsed.values())
    if "BB50004" not in parsed:
        print("BB50004 missing -- running it.", flush=True)
        state = load_minimal_state(CHKPT)
        row = run_bm("BB50004", state)
        rows.append(row)

    # Sort by BM.
    rows.sort(key=lambda r: r["bm"])

    # Build CSV with consistent fields.
    base_fields = ["bm", "n_seqs", "total_L",
                   "sp_baseline", "tc_baseline", "t_baseline_s",
                   "sp_coupledA", "tc_coupledA", "t_coupledA_s",
                   "sp_coupledB", "tc_coupledB", "t_coupledB_s",
                   "sp_diff_A", "sp_diff_B",
                   "jaccard_base_A", "jaccard_base_B", "jaccard_A_B",
                   "n_pairs_base", "n_pairs_A", "n_pairs_B",
                   "n_added_A", "n_removed_A", "n_added_B", "n_removed_B",
                   "n_merged_A", "n_coupled_committed_A", "n_demoted_A",
                   "n_merged_B", "n_coupled_committed_B", "n_demoted_B"]
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=base_fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in base_fields})
    print(f"\nWrote {OUT_CSV} ({len(rows)} rows)")


if __name__ == "__main__":
    sys.exit(main())
