"""Investigation 1: do TKF-DP-coupled MSAs actually differ from baseline_fsa?

For each (BM, method) in {baseline_fsa, tkfdp_coupled, tkfdp_coupled_b}:
 - run the method, save predicted MSA (col_assignments)
 - compute SP score against ref
 - extract pair-set: {(seq_a, seq_b, res_i, res_j)} of all matched residue
   pairs in the predicted MSA
For each BM:
 - Hamming-fraction (Jaccard) of pair-sets between baseline & coupled
 - SP improvement: SP(coupled) - SP(baseline)
 - Re-run coupled with verbose=True to extract n_coupled_committed

CPU-only. Output: analysis/msa_diff_bali3.csv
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

# Force CPU-only -- the live eval_balibase.py is on GPU 1.
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "experiments"))

# Hook into ~/tkf-mixdom for FSA + scoring.
TKFMIXDOM_ROOT = Path.home() / "tkf-mixdom" / "python"
sys.path.insert(0, str(TKFMIXDOM_ROOT))

from tkfmixdom.jax.evaluate.metrics import sp_score, tc_score                     # noqa
from tkfmixdom.jax.util.io import AA_TO_INT, read_fasta                            # noqa
from tkfmixdom.jax.tree.fsa_anneal import (                                        # noqa
    compute_pairwise_posteriors, sequence_annealing, select_pairs_full,
)
from tkfmixdom.jax.core.protein import rate_matrix_lg                              # noqa

from test_balibase_postprocess import (                                            # noqa
    load_minimal_state, _msa_from_col_assignments,
)
from tkfdp.coupled_annealing import (                                              # noqa
    coupled_sequence_annealing, build_boost_state,
)


BMS = [
    "BB11001", "BB11005", "BB11020", "BB12012",
    "BB20011",  # smaller substitute for BB20003 (74 seqs is too big for CPU)
    "BB30017",  # smaller substitute for BB30001 (116 seqs is too big for CPU)
    "BB40010",  # smaller substitute for BB40001 (28 seqs)
    "BB50004",  # smaller substitute for BB50001 (34 seqs)
]

BALI_ROOT = Path.home() / "bio-datasets" / "data" / "balibase" / "bench1.0" / "bali3"
CHKPT = REPO / "results" / "exp2_v2_K4_top1000_tsb_emwarm" / "_best_chkpt"

OUT_CSV = REPO / "analysis" / "msa_diff_bali3.csv"
ARTIFACTS_DIR = REPO / "analysis" / "artifacts_inv1"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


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
    """Extract the pair-set of matched-residue pairs.

    For each pair of sequences (a, b) and each MSA column, if both have
    a residue (not gap), record (a, b, residue_index_in_a, residue_index_in_b).
    Residue indices are 0-based positions in the ungapped sequence.
    """
    # Build per-row residue-index-by-column.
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
    if union == 0:
        return 1.0
    return inter / union


def run_baseline_fsa(seqs, cache):
    pair_post = cache["pair_post"]
    n = len(seqs); seq_lens = [len(seqs[k]) for k in seqs]
    names = list(seqs.keys())
    col_assignments, msa_length = sequence_annealing(
        n, seq_lens, dict(pair_post), n_iterations=5, verbose=False)
    return _msa_from_col_assignments(seqs, names, col_assignments, msa_length)


def run_coupled(seqs, state, cache, scoring_mode="log_M",
                prior_coup=0.01, lambda_pair=1.0, capture_verbose=True):
    """Run coupled annealer; capture stdout for verbose log if requested."""
    pair_post = cache["pair_post"]
    boost_states = cache["boost_states"]
    n = len(seqs); seq_lens = [len(seqs[k]) for k in seqs]
    names = list(seqs.keys())
    pair_post_np = {k: np.asarray(v) for k, v in pair_post.items()}
    buf = io.StringIO()
    ctx = contextlib.redirect_stdout(buf) if capture_verbose else \
          contextlib.nullcontext()
    with ctx:
        col_assignments, msa_length = coupled_sequence_annealing(
            n, seq_lens, pair_post_np, boost_states=boost_states,
            n_iterations=5, q_min=0.1, mu_min=0.1,
            max_pairs_per_anchor=32,
            scoring_mode=scoring_mode,
            prior_coup=prior_coup, lambda_pair=lambda_pair,
            verbose=capture_verbose,
        )
    msa = _msa_from_col_assignments(seqs, names, col_assignments, msa_length)
    return msa, buf.getvalue()


# Regex to parse 'merged X edges (Y as part of a coupled pair, Z demoted)'
_MERGE_RE = re.compile(
    r"merged\s+(\d+)\s+edges\s*\((\d+)\s+as part of a coupled pair,\s*(\d+)\s+demoted\)"
)


def parse_verbose(text):
    m = _MERGE_RE.search(text)
    if not m:
        return None, None, None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def write_msa_fasta(path, msa, names):
    from tkfmixdom.jax.util.io import INT_TO_AA
    with open(path, "w") as f:
        for n in names:
            row = msa[n]
            s = "".join("-" if v < 0 else INT_TO_AA.get(int(v), "X") for v in row)
            f.write(f">{n}\n{s}\n")


def main():
    print("Loading TKF-DP K=4 emwarm checkpoint...")
    state = load_minimal_state(CHKPT)
    print(f"  K_c={state.K_c}, A={state.A}")

    # Load LG08 once.
    Q_lg, pi_lg = rate_matrix_lg()

    rows = []
    for bm in BMS:
        in_path = BALI_ROOT / "in" / bm
        ref_path = BALI_ROOT / "ref" / bm
        if not in_path.exists() or not ref_path.exists():
            print(f"  {bm}: SKIP (missing files)")
            continue

        seqs = load_seqs(in_path)
        ref = load_ref(ref_path)
        names = list(seqs.keys())
        n = len(seqs)
        total_L = sum(len(v) for v in seqs.values())
        print(f"\n=== {bm}: n_seqs={n}, total_L={total_L} ===")

        t0 = time.time()
        # Per-BM cache of pair_post + boost_states.
        cache = {}
        pairs = select_pairs_full(n)
        print(f"  Computing pairwise posteriors ({len(pairs)} pairs)...")
        pair_post, pair_taus = compute_pairwise_posteriors(
            seqs, pairs, model='tkf92', Q=Q_lg, pi=pi_lg)
        cache["pair_post"] = pair_post
        cache["pair_taus"] = pair_taus
        print(f"  pair_post done in {time.time() - t0:.1f}s")

        t1 = time.time()
        seqs_int = [np.asarray(seqs[nm]) for nm in names]
        pair_post_np = {k: np.asarray(v) for k, v in pair_post.items()}
        boost_states = build_boost_state(pair_post_np, pair_taus,
                                         seqs_int, state)
        cache["boost_states"] = boost_states
        print(f"  boost_states done in {time.time() - t1:.1f}s")

        # Run baseline_fsa.
        t1 = time.time()
        msa_base = run_baseline_fsa(seqs, cache)
        sp_base = float(sp_score(msa_base, ref))
        tc_base = float(tc_score(msa_base, ref))
        t_base = time.time() - t1
        print(f"  baseline_fsa: SP={sp_base:.4f} TC={tc_base:.4f} t={t_base:.1f}s")

        # Run tkfdp_coupled (Design A).
        t1 = time.time()
        msa_A, log_A = run_coupled(seqs, state, cache,
                                   scoring_mode="log_M",
                                   prior_coup=0.01, lambda_pair=1.0,
                                   capture_verbose=True)
        sp_A = float(sp_score(msa_A, ref))
        tc_A = float(tc_score(msa_A, ref))
        t_A = time.time() - t1
        n_merge_A, n_coup_A, n_dem_A = parse_verbose(log_A)
        print(f"  tkfdp_coupled (A): SP={sp_A:.4f} TC={tc_A:.4f} t={t_A:.1f}s "
              f"merged={n_merge_A} coupled={n_coup_A} demoted={n_dem_A}")

        # Run tkfdp_coupled_b (Design B).
        t1 = time.time()
        msa_B, log_B = run_coupled(seqs, state, cache,
                                   scoring_mode="posterior",
                                   prior_coup=0.01, lambda_pair=1.0,
                                   capture_verbose=True)
        sp_B = float(sp_score(msa_B, ref))
        tc_B = float(tc_score(msa_B, ref))
        t_B = time.time() - t1
        n_merge_B, n_coup_B, n_dem_B = parse_verbose(log_B)
        print(f"  tkfdp_coupled_b (B): SP={sp_B:.4f} TC={tc_B:.4f} t={t_B:.1f}s "
              f"merged={n_merge_B} coupled={n_coup_B} demoted={n_dem_B}")

        # Compute pair-sets and Jaccard.
        ps_base = msa_pairs(msa_base, names)
        ps_A = msa_pairs(msa_A, names)
        ps_B = msa_pairs(msa_B, names)
        jacc_A = jaccard(ps_base, ps_A)
        jacc_B = jaccard(ps_base, ps_B)
        jacc_AB = jaccard(ps_A, ps_B)
        print(f"  Jaccard(base, A)={jacc_A:.4f}  Jaccard(base, B)={jacc_B:.4f}  "
              f"Jaccard(A, B)={jacc_AB:.4f}")
        print(f"  |pair-sets|: base={len(ps_base)} A={len(ps_A)} B={len(ps_B)}")
        print(f"  |base ∆ A|={len(ps_base ^ ps_A)} (added={len(ps_A - ps_base)} "
              f"removed={len(ps_base - ps_A)})")
        print(f"  |base ∆ B|={len(ps_base ^ ps_B)} (added={len(ps_B - ps_base)} "
              f"removed={len(ps_base - ps_B)})")

        # Write MSAs.
        write_msa_fasta(ARTIFACTS_DIR / f"{bm}_baseline.fa", msa_base, names)
        write_msa_fasta(ARTIFACTS_DIR / f"{bm}_coupled_A.fa", msa_A, names)
        write_msa_fasta(ARTIFACTS_DIR / f"{bm}_coupled_B.fa", msa_B, names)

        rows.append(dict(
            bm=bm, n_seqs=n, total_L=total_L,
            sp_baseline=sp_base, tc_baseline=tc_base,
            sp_coupledA=sp_A, tc_coupledA=tc_A,
            sp_coupledB=sp_B, tc_coupledB=tc_B,
            sp_diff_A=sp_A - sp_base, sp_diff_B=sp_B - sp_base,
            jaccard_base_A=jacc_A, jaccard_base_B=jacc_B, jaccard_A_B=jacc_AB,
            n_pairs_base=len(ps_base), n_pairs_A=len(ps_A), n_pairs_B=len(ps_B),
            n_added_A=len(ps_A - ps_base),
            n_removed_A=len(ps_base - ps_A),
            n_added_B=len(ps_B - ps_base),
            n_removed_B=len(ps_base - ps_B),
            n_merged_A=n_merge_A, n_coupled_committed_A=n_coup_A,
            n_demoted_A=n_dem_A,
            n_merged_B=n_merge_B, n_coupled_committed_B=n_coup_B,
            n_demoted_B=n_dem_B,
            t_baseline_s=t_base, t_coupledA_s=t_A, t_coupledB_s=t_B,
        ))

    # Write CSV.
    with open(OUT_CSV, "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow(r)
    print(f"\nWrote {OUT_CSV} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
