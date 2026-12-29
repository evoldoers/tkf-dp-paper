"""Analyse the PF00027 (cNMP/CAP) deep-MSA test:

For each of the two trained H's (PDB-seeded, random-init):
  - Recall vs the PDB contact set: how many of 1cgp's Cα<8Å pairs are
    in the final partition?
  - Precision: of pairs in the final partition, how many are PDB contacts
    or PDB-near (Cα<10Å)?
  - Top-15 most-favoured H entries.

Also: run the *unsupervised* partition Gibbs at a converged H (the
PDB-seeded H, fixed) to see what the partition would converge to from
scratch — this tells us whether the H itself is "DCA-like" enough to
recover contacts via Gibbs alone, independent of init.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("JAX_ENABLE_X64", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from tkfdp.bio import parse_stockholm, PFAM_SEED_DIR
from tkfdp.lg08 import ALPHA_ORDER
from tkfdp.pdb_contacts import pdb_contacts_for_family
from tkfdp.pfam_data import families_from_list


def load_pdb_contact_set(family: str, keep_mask: np.ndarray, threshold: float = 8.0):
    """Return the PDB-derived set of (i_filt, j_filt) contact pairs (i<j),
    in *filtered* column indexing matching what training used."""
    seqs = parse_stockholm(PFAM_SEED_DIR / f"{family}.sto")
    info = pdb_contacts_for_family(family, seqs, distance_threshold=threshold,
                                     min_separation=4)
    if info is None:
        return set(), set()
    orig_to_filt = -np.ones(len(keep_mask), dtype=np.int64)
    orig_to_filt[keep_mask] = np.arange(keep_mask.sum())
    pairs_set = set()
    for (i_o, j_o) in info.contact_pairs:
        if i_o < len(keep_mask) and j_o < len(keep_mask):
            i_f, j_f = orig_to_filt[i_o], orig_to_filt[j_o]
            if i_f >= 0 and j_f >= 0:
                pairs_set.add((min(int(i_f), int(j_f)), max(int(i_f), int(j_f))))

    # Also compute a *near* set (Cα<10Å) for precision
    info10 = pdb_contacts_for_family(family, seqs, distance_threshold=10.0,
                                       min_separation=4)
    near_set = set()
    if info10 is not None:
        for (i_o, j_o) in info10.contact_pairs:
            if i_o < len(keep_mask) and j_o < len(keep_mask):
                i_f, j_f = orig_to_filt[i_o], orig_to_filt[j_o]
                if i_f >= 0 and j_f >= 0:
                    near_set.add((min(int(i_f), int(j_f)), max(int(i_f), int(j_f))))
    return pairs_set, near_set


def load_partition(path: Path, family: str) -> set[tuple[int, int]]:
    with open(path) as f:
        d = json.load(f)
    pairs = d.get(family, [])
    return {(min(a, b), max(a, b)) for a, b in pairs}


def top_pairs(H: np.ndarray, k: int = 15):
    iu = np.triu_indices(20, k=1)
    off = H[iu]
    order = np.argsort(off)
    return [(ALPHA_ORDER[iu[0][i]], ALPHA_ORDER[iu[1][i]], float(off[i])) for i in order[:k]]


def main():
    family = "PF00027"

    print(f"Loading {family} ...")
    families, masks = families_from_list([family], min_cherries=5,
                                          return_keep_masks=True)
    fc = families[0]
    keep_mask = masks[0]
    L = fc.L
    print(f"  filt L = {L} (orig L = {len(keep_mask)})")
    print(f"  cherries = {fc.n_cherries}")

    pdb_pairs, pdb_near = load_pdb_contact_set(family, keep_mask, threshold=8.0)
    print(f"  PDB contacts (Cα<8Å): {len(pdb_pairs)}")
    print(f"  PDB near (Cα<10Å):    {len(pdb_near)}")
    print(f"  total possible pairs at filt L={L} (excl |i-j|<=4): "
          f"~{L*(L-9)//2}")

    runs = [
        ("PDB-seeded", Path("results/exp2_pf00027_pdb")),
        ("Random",     Path("results/exp2_pf00027_random")),
    ]
    for label, run_dir in runs:
        print(f"\n=== {label} ===")
        H = np.load(run_dir / "H_pooled.npy")
        part = load_partition(run_dir / "final_partitions.json", family)
        print(f"  ‖H‖_F = {np.linalg.norm(H):.2f}")
        print(f"  Final partition pairs: {len(part)}")
        if pdb_pairs:
            tp = part & pdb_pairs
            tp_near = part & pdb_near
            recall = len(tp) / len(pdb_pairs)
            precision = len(tp) / max(len(part), 1)
            precision_near = len(tp_near) / max(len(part), 1)
            print(f"  Pairs ∩ PDB(<8Å):  {len(tp)}/{len(pdb_pairs)}  "
                  f"recall={recall:.2%}, precision={precision:.2%}")
            print(f"  Pairs ∩ PDB(<10Å): {len(tp_near)}/{len(pdb_near)}  "
                  f"precision-with-near={precision_near:.2%}")
            # Random baseline for context: if k pairs were drawn uniformly at random
            # from the |i-j|>4 universe of size U, expected hits = k * |pdb_pairs|/U
            U = L*(L-9)//2
            expected_random_hits = len(part) * len(pdb_pairs) / max(U, 1)
            print(f"  (random-baseline expected hits = {expected_random_hits:.1f})")
        print(f"  Top-10 favoured H entries (most negative):")
        for a, b, v in top_pairs(H, k=10):
            print(f"    {a}-{b}: {v:+.3f}")


if __name__ == "__main__":
    main()
