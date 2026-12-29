"""Run inv2 for the missing BMs (BB40010 and BB50004) and merge with the
parsed log results from the previous run, writing the final
analysis/coupled_edges_vs_pdb_contacts.csv.
"""
from __future__ import annotations

import csv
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

from tkfmixdom.jax.util.io import AA_TO_INT, INT_TO_AA, read_fasta              # noqa
from tkfmixdom.jax.tree.fsa_anneal import (                                      # noqa
    compute_pairwise_posteriors, select_pairs_full,
)
from tkfmixdom.jax.core.protein import rate_matrix_lg                            # noqa

from test_balibase_postprocess import load_minimal_state                         # noqa
from tkfdp.coupled_annealing import (                                            # noqa
    build_boost_state, log_M_field_for_pair,
)
from tkfdp.balibase_pdb_contacts import (                                        # noqa
    contacts_for_seq, parse_balibase_pdb_name, map_balibase_seq_to_pdb,
)


# Just BB50004 (BB40010 has only 4-char names; the new parser handles them)
BMS_TO_RUN = ["BB40010", "BB50004"]
INV2_LOG = REPO / "analysis" / "inv2.log"

BALI_ROOT = Path.home() / "bio-datasets" / "data" / "balibase" / "bench1.0" / "bali3"
CHKPT = REPO / "results" / "exp2_v2_K4_top1000_tsb_emwarm" / "_best_chkpt"

OUT_CSV = REPO / "analysis" / "coupled_edges_vs_pdb_contacts.csv"
ARTIFACTS_DIR = REPO / "analysis" / "artifacts_inv2"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

K_VALUES = [10, 20, 50, 100]
Q_MIN = 0.1


def load_seqs(path):
    out = {}
    for name, seq in read_fasta(str(path)):
        clean = "".join(c for c in seq if c.isalpha())
        out[name] = np.array([AA_TO_INT.get(c.upper(), 20) for c in clean],
                             dtype=np.int32)
    return out


def seq_to_letters(arr):
    return "".join(INT_TO_AA.get(int(v), "X") for v in arr)


def find_pdb_seq(seqs):
    for name in seqs:
        if parse_balibase_pdb_name(name) is not None:
            return name
    return None


def aggregate_logM_for_anchor_seq(anchor_idx, names, seqs, pair_post,
                                  pair_taus, boost_states, state):
    anchor_name = names[anchor_idx]
    L_x = len(seqs[anchor_name])
    best_abs = np.zeros((L_x, L_x), dtype=float)
    n_anchors_total = 0
    n_pairs_processed = 0
    for sj in range(len(names)):
        if sj == anchor_idx:
            continue
        if (anchor_idx, sj) in pair_post:
            si_key, sj_key = anchor_idx, sj
            transposed = False
        elif (sj, anchor_idx) in pair_post:
            si_key, sj_key = sj, anchor_idx
            transposed = True
        else:
            continue
        bs = boost_states.get((si_key, sj_key))
        if bs is None:
            continue
        post = np.asarray(pair_post[(si_key, sj_key)])
        if transposed:
            post = post.T
        L_anchor, L_Y = post.shape
        if L_anchor != L_x:
            continue
        mask_anchor = post >= Q_MIN
        n_anchors_total += int(mask_anchor.sum())
        anchor_pos = np.argwhere(mask_anchor)
        if anchor_pos.shape[0] < 2:
            continue
        n_pairs_processed += 1
        for (ia, ja) in anchor_pos:
            if not transposed:
                bx, by = int(ia), int(ja)
            else:
                bx, by = int(ja), int(ia)
            field = log_M_field_for_pair(bs, bx, by)
            if not transposed:
                field_anchor_y = field
            else:
                field_anchor_y = field.T
            absvals = np.abs(field_anchor_y) * mask_anchor.astype(float)
            per_ip = absvals.max(axis=1)
            ia_int = int(ia)
            np.maximum(best_abs[ia_int], per_ip, out=best_abs[ia_int])
            np.maximum(best_abs[:, ia_int], per_ip, out=best_abs[:, ia_int])
    return best_abs, n_anchors_total, n_pairs_processed


def topK_pairs(best_abs, K, min_separation=4):
    L = best_abs.shape[0]
    rows = []
    for i in range(L):
        for j in range(i + 1, L):
            if j - i <= min_separation:
                continue
            v = float(best_abs[i, j])
            if v <= 0.0:
                continue
            rows.append((v, i, j))
    rows.sort(key=lambda x: -x[0])
    return rows[:K]


def parse_inv2_log(path: Path) -> dict:
    """Parse inv2.log into per-BM rows for the BMs that completed."""
    text = path.read_text()
    blocks = re.split(r"=== (BB\d+) ===", text)
    rows = {}
    for i in range(1, len(blocks), 2):
        bm = blocks[i]
        body = blocks[i + 1] if i + 1 < len(blocks) else ""
        d = {"bm": bm}
        m = re.search(r"Anchor: (\S+), len=(\d+)", body)
        if m:
            d["anchor_seq"] = m.group(1)
            d["n_seq_residues"] = int(m.group(2))
        m = re.search(r"PDB: (\S+) chain=(?:'(.+?)'|None) "
                      r"n_pdb_residues=(\d+) n_mapped=(\d+)/(\d+)", body)
        if m:
            d["pdb_id"] = m.group(1)
            d["chain"] = m.group(2) or ""
            d["n_pdb_residues"] = int(m.group(3))
            d["n_mapped"] = int(m.group(4))
        m = re.search(r"PDB contacts \(Cα<8Å, \|i-j\|>4\): (\d+)", body)
        if m:
            d["n_contacts"] = int(m.group(1))
        m = re.search(r"log_M aggregation done.*?n_anchor_residue_pos=(\d+) "
                      r"across (\d+) sequence-pairs", body)
        if m:
            d["n_anchor_positions"] = int(m.group(1))
            d["n_pairs_processed"] = int(m.group(2))
        for K in K_VALUES:
            m = re.search(rf"K=\s*{K}: top \|log M\| pairs=(\d+)\s+hits=(\d+)\s+"
                          rf"precision=([\d.]+)", body)
            if m:
                d[f"K{K}_n_top"] = int(m.group(1))
                d[f"K{K}_n_hits"] = int(m.group(2))
                d[f"K{K}_precision"] = float(m.group(3))
        if "K10_n_top" in d and "n_contacts" in d:
            d["status"] = "ok"
            rows[bm] = d
        elif "BB40010" in body and "no PDB-derived seq" in body:
            d["status"] = "no_pdb_derived_seq_OLD_PARSER"
            # Don't add — we'll re-run with the new parser.
    return rows


def run_bm(bm: str, state) -> dict:
    """Run inv2 for one BM."""
    in_path = BALI_ROOT / "in" / bm
    seqs = load_seqs(in_path)
    names = list(seqs.keys())
    anchor_name = find_pdb_seq(seqs)
    if anchor_name is None:
        return dict(bm=bm, status="no_pdb_derived_seq")
    anchor_idx = names.index(anchor_name)
    ungapped = seq_to_letters(seqs[anchor_name])
    print(f"\n=== {bm} ===", flush=True)
    print(f"  Anchor: {anchor_name}, len={len(ungapped)}", flush=True)

    bali_map = map_balibase_seq_to_pdb(anchor_name, ungapped)
    if bali_map is None:
        return dict(bm=bm, anchor_seq=anchor_name,
                    pdb_id=anchor_name[:4],
                    status="pdb_mapping_failed")
    print(f"  PDB: {bali_map.pdb_id} chain={bali_map.chain_id!r} "
          f"n_pdb_residues={bali_map.n_pdb_residues} "
          f"n_mapped={bali_map.n_mapped}/{bali_map.n_seq_residues}", flush=True)

    contacts = contacts_for_seq(anchor_name, ungapped,
                                threshold=8.0, min_separation=4)
    if contacts is None or len(contacts) == 0:
        return dict(bm=bm, anchor_seq=anchor_name,
                    pdb_id=bali_map.pdb_id, chain=bali_map.chain_id,
                    status="no_contacts")
    n_contacts = len(contacts)
    print(f"  PDB contacts (Cα<8Å, |i-j|>4): {n_contacts}", flush=True)

    Q_lg, pi_lg = rate_matrix_lg()
    n = len(names)
    pairs = select_pairs_full(n)
    t0 = time.time()
    print(f"  Computing pairwise posteriors ({len(pairs)} pairs)...", flush=True)
    pair_post, pair_taus = compute_pairwise_posteriors(
        seqs, pairs, model='tkf92', Q=Q_lg, pi=pi_lg)
    print(f"    done in {time.time() - t0:.1f}s", flush=True)

    t1 = time.time()
    seqs_int = [np.asarray(seqs[nm]) for nm in names]
    pair_post_np = {k: np.asarray(v) for k, v in pair_post.items()}
    boost_states = build_boost_state(pair_post_np, pair_taus, seqs_int, state)
    print(f"  boost_states done in {time.time() - t1:.1f}s", flush=True)

    t1 = time.time()
    best_abs, n_anc_total, n_pairs_proc = aggregate_logM_for_anchor_seq(
        anchor_idx, names, seqs, pair_post_np, pair_taus, boost_states, state)
    print(f"  log_M aggregation done in {time.time() - t1:.1f}s "
          f"(n_anchor_residue_pos={n_anc_total} across "
          f"{n_pairs_proc} sequence-pairs)", flush=True)

    per_K = {}
    for K in K_VALUES:
        top = topK_pairs(best_abs, K, min_separation=4)
        top_pairs_set = {(i, j) for _v, i, j in top}
        hits = top_pairs_set & contacts
        per_K[K] = (len(top), len(hits))
        print(f"  K={K:3d}: top |log M| pairs={len(top)} hits={len(hits)} "
              f"precision={len(hits)/max(len(top),1):.3f}", flush=True)

    L = len(ungapped)
    n_total_pairs = sum(1 for i in range(L) for j in range(i+1, L) if j-i > 4)
    baseline_density = n_contacts / max(n_total_pairs, 1)

    art_path = ARTIFACTS_DIR / f"{bm}_top100.csv"
    with open(art_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "i", "j", "abs_logM", "is_pdb_contact"])
        top100 = topK_pairs(best_abs, 100, min_separation=4)
        for rank, (v, i, j) in enumerate(top100, 1):
            w.writerow([rank, i, j, v, int((i, j) in contacts)])

    row = dict(
        bm=bm, anchor_seq=anchor_name, pdb_id=bali_map.pdb_id,
        chain=bali_map.chain_id,
        n_pdb_residues=bali_map.n_pdb_residues,
        n_seq_residues=bali_map.n_seq_residues,
        n_mapped=bali_map.n_mapped,
        n_contacts=n_contacts,
        n_total_pairs_with_sep=n_total_pairs,
        baseline_density=baseline_density,
        n_anchor_positions=n_anc_total,
        n_pairs_processed=n_pairs_proc,
        status="ok",
    )
    for K in K_VALUES:
        n_top, n_hits = per_K[K]
        row[f"K{K}_n_top"] = n_top
        row[f"K{K}_n_hits"] = n_hits
        row[f"K{K}_precision"] = n_hits / max(n_top, 1)
        row[f"K{K}_enrichment_over_baseline"] = (
            (n_hits / max(n_top, 1)) / max(baseline_density, 1e-9)
        )
    return row


def main():
    parsed = parse_inv2_log(INV2_LOG)
    print(f"Parsed {len(parsed)} BMs from log: {sorted(parsed.keys())}",
          flush=True)
    rows_by_bm = dict(parsed)

    state = None
    for bm in BMS_TO_RUN:
        if bm in rows_by_bm:
            print(f"  {bm} already in parsed log; skipping re-run.", flush=True)
            continue
        if state is None:
            print("Loading TKF-DP K=4 emwarm checkpoint...", flush=True)
            state = load_minimal_state(CHKPT)
        try:
            row = run_bm(bm, state)
            rows_by_bm[bm] = row
        except Exception as e:
            print(f"  {bm} FAILED: {e!r}", flush=True)
            rows_by_bm[bm] = dict(bm=bm, status=f"error: {e!r}")

    # Add background fields for parsed rows (if missing).
    for bm, r in rows_by_bm.items():
        if r.get("status") != "ok" or "n_total_pairs_with_sep" in r:
            continue
        L = r.get("n_seq_residues") or r.get("n_mapped") or 0
        if L > 0 and "n_contacts" in r:
            n_total = sum(1 for i in range(L) for j in range(i+1, L) if j-i > 4)
            r["n_total_pairs_with_sep"] = n_total
            r["baseline_density"] = r["n_contacts"] / max(n_total, 1)
            for K in K_VALUES:
                if f"K{K}_precision" in r:
                    r[f"K{K}_enrichment_over_baseline"] = (
                        r[f"K{K}_precision"] / max(r["baseline_density"], 1e-9)
                    )

    rows = [rows_by_bm[bm] for bm in sorted(rows_by_bm.keys())]
    all_fields = set()
    for r in rows:
        all_fields |= set(r.keys())
    base_order = ["bm", "anchor_seq", "pdb_id", "chain", "status",
                  "n_pdb_residues", "n_seq_residues", "n_mapped",
                  "n_contacts", "n_total_pairs_with_sep", "baseline_density",
                  "n_anchor_positions", "n_pairs_processed"]
    for K in K_VALUES:
        base_order += [f"K{K}_n_top", f"K{K}_n_hits", f"K{K}_precision",
                       f"K{K}_enrichment_over_baseline"]
    final_fields = [f for f in base_order if f in all_fields]
    final_fields += sorted(all_fields - set(final_fields))

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=final_fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in final_fields})
    print(f"\nWrote {OUT_CSV} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
