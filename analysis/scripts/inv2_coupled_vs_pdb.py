"""Investigation 2: do high-|log M| candidate coupled-edges hit PDB contacts?

For each BM, pick the first PDB-derived sequence X. For every other
sequence Y in the BM:
  - build the per-pair boost state
  - enumerate all candidate anchor (i, j) residue-pairs in (X, Y) with
    pair-posterior >= q_min
  - for each anchor (i, j), compute log_M_field_for_pair which gives
    log M(i, j; i', j') over all (i', j')
  - filter to entries with anchor q >= q_min for both
  - aggregate by (i, i') residue-pair-in-X: max |log M| over (j, j', Y)

Then take the top-K (i, i') by |log M| and check the hit rate against
PDB Cα contacts (< 8 Å, |i - i'| > 4) of X.

CPU-only.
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
import jax.numpy as jnp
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


BMS = [
    "BB11001", "BB11005", "BB11020", "BB12012",
    "BB20011", "BB30017", "BB40010", "BB50004",
]

BALI_ROOT = Path.home() / "bio-datasets" / "data" / "balibase" / "bench1.0" / "bali3"
CHKPT = REPO / "results" / "exp2_v2_K4_top1000_tsb_emwarm" / "_best_chkpt"

OUT_CSV = REPO / "analysis" / "coupled_edges_vs_pdb_contacts.csv"
ARTIFACTS_DIR = REPO / "analysis" / "artifacts_inv2"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

K_VALUES = [10, 20, 50, 100]
Q_MIN = 0.1
MU_MIN = 0.0   # we want all positive |log M| candidate pairs, even small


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
    """Return the first sequence name that's PDB-derived (parseable)."""
    for name in seqs:
        if parse_balibase_pdb_name(name) is not None:
            return name
    return None


def aggregate_logM_for_anchor_seq(anchor_idx, names, seqs, pair_post,
                                  pair_taus, boost_states, state):
    """Build a dict: (i, i') in anchor seq -> max |log M| over all
    (j, j', Y) where (i, j) and (i', j') are anchor-quality matches in
    pair (anchor, Y).

    anchor_idx: index of anchor sequence in `names`.
    """
    anchor_name = names[anchor_idx]
    L_x = len(seqs[anchor_name])
    # Build a (L_x, L_x) array of best |log M| seen so far.
    best_abs = np.zeros((L_x, L_x), dtype=float)
    n_anchors_total = 0
    n_pairs_processed = 0

    for sj in range(len(names)):
        if sj == anchor_idx:
            continue
        # Determine pair direction in pair_posteriors / boost_states.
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
            post = post.T  # now post is (L_anchor, L_Y)
        L_anchor, L_Y = post.shape
        if L_anchor != L_x:
            continue
        # Anchors: positions where pair-posterior >= Q_MIN.
        # In bs coordinates: if not transposed, bs is over (anchor, Y).
        # If transposed, bs is over (Y, anchor) and we need to swap.
        # log_M_field_for_pair(bs, i, j) returns (L_X_bs, L_Y_bs) array
        # of log M(i, j; i', j') over the bs.gamma shape.
        Lbs_x, Lbs_y = bs.gamma.shape[0], bs.gamma.shape[1]
        # Pre-collect anchors across all (i_anchor, j_Y).
        mask_anchor = post >= Q_MIN
        n_anchors_total += int(mask_anchor.sum())
        anchor_pos = np.argwhere(mask_anchor)  # (n_anc, 2): (i_anchor, j_Y)
        if anchor_pos.shape[0] < 2:
            continue
        n_pairs_processed += 1
        # For each anchor (i, j), compute log_M field; aggregate to (i, i').
        for (ia, ja) in anchor_pos:
            # Map to bs coordinates.
            if not transposed:
                bx, by = int(ia), int(ja)
            else:
                bx, by = int(ja), int(ia)
            field = log_M_field_for_pair(bs, bx, by)  # shape (Lbs_x, Lbs_y)
            # For each anchor partner (i_b, j_b), only keep where post[i_b,j_b] >= Q_MIN.
            # The field is in bs coords; map back: anchor coords are
            # (i_anchor, j_Y) in post = (anchor, Y).
            if not transposed:
                # field axes are (anchor, Y)
                field_anchor_y = field
            else:
                # field axes are (Y, anchor) -> transpose
                field_anchor_y = field.T  # (anchor, Y)
            # Now field_anchor_y has shape (L_anchor, L_Y).
            # Multiply elementwise by mask_anchor (to keep only anchor partners).
            absvals = np.abs(field_anchor_y) * mask_anchor.astype(float)
            # Aggregate: for each i' in anchor, take MAX over j' in Y.
            # absvals[i', j'] -> per_ip[i'] = max over j'.
            per_ip = absvals.max(axis=1)  # (L_anchor,)
            # Update best_abs[ia, :] = max(best_abs[ia, :], per_ip).
            ia_int = int(ia)
            np.maximum(best_abs[ia_int], per_ip, out=best_abs[ia_int])
            # Symmetric update.
            np.maximum(best_abs[:, ia_int], per_ip, out=best_abs[:, ia_int])
    return best_abs, n_anchors_total, n_pairs_processed


def topK_pairs(best_abs, K, min_separation=4):
    """Return top-K (i, i') pairs (i < i') by best_abs[i, i'], excluding
    diagonal and pairs with |i - i'| <= min_separation."""
    L = best_abs.shape[0]
    rows = []
    # iterate upper triangle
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


def main():
    print("Loading TKF-DP K=4 emwarm checkpoint...")
    state = load_minimal_state(CHKPT)
    print(f"  K_c={state.K_c}, A={state.A}")
    Q_lg, pi_lg = rate_matrix_lg()

    rows = []
    artifacts = {}
    for bm in BMS:
        in_path = BALI_ROOT / "in" / bm
        if not in_path.exists():
            print(f"{bm}: SKIP (missing input)")
            continue
        seqs = load_seqs(in_path)
        names = list(seqs.keys())
        anchor_name = find_pdb_seq(seqs)
        if anchor_name is None:
            print(f"{bm}: SKIP (no PDB-derived seq)")
            rows.append(dict(bm=bm, anchor_seq="", pdb_id="", chain="",
                             status="no_pdb_derived_seq"))
            continue
        anchor_idx = names.index(anchor_name)
        ungapped = seq_to_letters(seqs[anchor_name])

        print(f"\n=== {bm} ===")
        print(f"  Anchor: {anchor_name}, len={len(ungapped)}")

        # Map anchor to PDB.
        bali_map = map_balibase_seq_to_pdb(anchor_name, ungapped)
        if bali_map is None:
            print(f"  SKIP: could not map {anchor_name} to PDB")
            rows.append(dict(bm=bm, anchor_seq=anchor_name,
                             pdb_id=anchor_name[:4], chain="",
                             status="pdb_mapping_failed"))
            continue
        print(f"  PDB: {bali_map.pdb_id} chain={bali_map.chain_id!r} "
              f"n_pdb_residues={bali_map.n_pdb_residues} "
              f"n_mapped={bali_map.n_mapped}/{bali_map.n_seq_residues}")

        # Compute contacts.
        contacts = contacts_for_seq(anchor_name, ungapped,
                                    threshold=8.0, min_separation=4)
        if contacts is None or len(contacts) == 0:
            print(f"  SKIP: no contacts found")
            rows.append(dict(bm=bm, anchor_seq=anchor_name,
                             pdb_id=bali_map.pdb_id, chain=bali_map.chain_id,
                             status="no_contacts"))
            continue
        n_contacts = len(contacts)
        print(f"  PDB contacts (Cα<8Å, |i-j|>4): {n_contacts}")

        # Compute pair posteriors for all pairs in BM.
        n = len(names)
        pairs = select_pairs_full(n)
        t0 = time.time()
        print(f"  Computing pairwise posteriors ({len(pairs)} pairs)...")
        pair_post, pair_taus = compute_pairwise_posteriors(
            seqs, pairs, model='tkf92', Q=Q_lg, pi=pi_lg)
        print(f"    done in {time.time() - t0:.1f}s")

        # Build boost states.
        t1 = time.time()
        seqs_int = [np.asarray(seqs[nm]) for nm in names]
        pair_post_np = {k: np.asarray(v) for k, v in pair_post.items()}
        boost_states = build_boost_state(pair_post_np, pair_taus,
                                         seqs_int, state)
        print(f"  boost_states done in {time.time() - t1:.1f}s")

        # Aggregate log_M over (anchor, Y) for all Y, across all anchor (i, j).
        t1 = time.time()
        best_abs, n_anc_total, n_pairs_proc = \
            aggregate_logM_for_anchor_seq(
                anchor_idx, names, seqs, pair_post_np, pair_taus,
                boost_states, state)
        print(f"  log_M aggregation done in {time.time() - t1:.1f}s "
              f"(n_anchor_residue_pos={n_anc_total} across "
              f"{n_pairs_proc} sequence-pairs)")

        # For each K, count hits.
        per_K_hits = {}
        for K in K_VALUES:
            top = topK_pairs(best_abs, K, min_separation=4)
            top_pairs_set = {(i, j) for _v, i, j in top}
            hits = top_pairs_set & contacts
            per_K_hits[K] = (len(top), len(hits))
            print(f"  K={K:3d}: top |log M| pairs={len(top)} "
                  f"hits={len(hits)}  precision={len(hits)/max(len(top),1):.3f}")

        # Background: total possible pairs (with separation > 4).
        L = len(ungapped)
        n_total_pairs = sum(1 for i in range(L) for j in range(i+1, L) if j-i > 4)
        baseline_density = n_contacts / max(n_total_pairs, 1)

        # Save artifact: top-100 pair list with hit annotations.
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
            n_top, n_hits = per_K_hits[K]
            row[f"K{K}_n_top"] = n_top
            row[f"K{K}_n_hits"] = n_hits
            row[f"K{K}_precision"] = n_hits / max(n_top, 1)
            row[f"K{K}_enrichment_over_baseline"] = (
                (n_hits / max(n_top, 1)) / max(baseline_density, 1e-9)
            )
        rows.append(row)

    # Build full field set.
    all_fields = set()
    for r in rows:
        all_fields |= set(r.keys())
    # Order: bm first, then status fields, then numbers.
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
    print(f"\nWrote {OUT_CSV} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
