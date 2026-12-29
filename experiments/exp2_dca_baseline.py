"""Mean-field DCA baseline on the held-out target families.

Standard plain mfDCA recipe (Morcos et al. 2011, Marks et al. 2011):
  1. Build a one-hot MSA tensor X[n, i, a] of shape (N, L, A=21) including
     a "gap" symbol so positions remain comparable across sequences.
  2. Sequence reweighting: w_n = 1 / |{m: identity(n, m) >= θ}| with θ=0.8.
  3. Frequencies:
        f_i(a)     = (sum_n w_n X[n, i, a] + λ/A) / (M_eff + λ)
        f_ij(a, b) = (sum_n w_n X[n, i, a] X[n, j, b] + λ/A^2) / (M_eff + λ)
  4. Covariance: C_ij(a, b) = f_ij(a, b) - f_i(a) f_j(b).
  5. Reshape C as a (L*(A-1), L*(A-1)) matrix (drop the gap column to
     avoid singularity), invert: J = -C^{-1}.
  6. Frobenius score: F_ij = sqrt(sum_{a,b} J_ij(a,b)^2) where J_ij is
     the (A-1, A-1) block, with mean-removal in a, b.
  7. APC correction: D_ij = F_ij - F_i. * F_.j / F_..

We then rank pairs by D and report top-K precision and top-K recall vs
the PDB Cα<8Å contact set.

K = number of PDB contacts in the truth set is the natural top-K cutoff
for "fair" precision.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from tkfdp.bio import (AA_TO_IDX, GAP_INDEX, PFAM_SEED_DIR, encode_alignment,
                        parse_stockholm)
from tkfdp.pdb_contacts import pdb_contacts_for_family
from tkfdp.pfam_data import families_from_list

A_PLUS_GAP = 21


def encode_msa_with_gaps(family: str):
    """Returns X[n, i] in {0..20} with 20 = gap, plus the keep_mask used
    by training (so PDB contacts can be remapped to filtered cols).
    """
    seqs = parse_stockholm(PFAM_SEED_DIR / f"{family}.sto")
    names, M = encode_alignment(seqs)
    return names, M


def reweight(X: np.ndarray, theta: float = 0.8):
    """X: (N, L) int8 with values in {0..20}. Returns (N,) weights w_n."""
    N, L = X.shape
    w = np.ones(N, dtype=np.float64)
    for n in range(N):
        same = (X == X[n]).sum(axis=1)  # (N,)
        ident = same / L
        cluster = (ident >= theta).sum()
        w[n] = 1.0 / cluster
    return w


def mfdca_couplings(X: np.ndarray, w: np.ndarray, lam: float = 0.5):
    """Standard mfDCA, vectorized. Returns the L x L Frobenius+APC score matrix."""
    N, L = X.shape
    Meff = w.sum()

    # One-hot encoding of X: (N, L, A)
    X_oh = np.eye(A_PLUS_GAP, dtype=np.float64)[X]
    Xw = w[:, None, None] * X_oh

    # Frequencies (vectorized)
    f_i = Xw.sum(axis=0)                              # (L, A)
    f_i = (f_i + lam / A_PLUS_GAP) / (Meff + lam)
    f_ij = np.einsum('nia,njb->ijab', Xw, X_oh)       # (L, L, A, A)
    f_ij = (f_ij + lam / (A_PLUS_GAP * A_PLUS_GAP)) / (Meff + lam)

    # Covariance, vectorized (drop gap col at index 20)
    Aq = A_PLUS_GAP - 1
    C_blocks = f_ij[:, :, :Aq, :Aq] - f_i[:, None, :Aq, None] * f_i[None, :, None, :Aq]
    C = C_blocks.transpose(0, 2, 1, 3).reshape(L * Aq, L * Aq)
    try:
        J = -np.linalg.inv(C)
    except np.linalg.LinAlgError:
        d = C.shape[0]
        ridge = 1e-3 * np.trace(C) / d
        J = -np.linalg.inv(C + ridge * np.eye(d))

    # Frobenius score per (i, j), vectorized
    J_blocks = J.reshape(L, Aq, L, Aq).transpose(0, 2, 1, 3)        # (L, L, Aq, Aq)
    J_zero = (J_blocks
              - J_blocks.mean(axis=2, keepdims=True)
              - J_blocks.mean(axis=3, keepdims=True)
              + J_blocks.mean(axis=(2, 3), keepdims=True))
    F = np.sqrt((J_zero ** 2).sum(axis=(2, 3)))
    # symmetrize
    F = 0.5 * (F + F.T)
    np.fill_diagonal(F, 0.0)
    # APC correction
    F_dot = F.sum(axis=1)
    F_total = F.sum()
    APC = np.outer(F_dot, F_dot) / max(F_total, 1e-30)
    score = F - APC
    np.fill_diagonal(score, 0.0)
    return score


def evaluate_against_pdb(score: np.ndarray, pdb_pairs: set,
                          L: int, min_sep: int = 4):
    """Rank pairs (i, j), i<j, |i-j|>min_sep by score; report
    precision-at-K and recall-at-K for K = |pdb_pairs|."""
    pairs = []
    for i in range(L):
        for j in range(i + min_sep + 1, L):
            pairs.append((score[i, j], i, j))
    pairs.sort(reverse=True)
    K = len(pdb_pairs)
    if K == 0:
        return dict(K=0, hits_at_K=0, precision_at_K=0.0, recall_at_K=0.0,
                    top_pairs=[(int(i), int(j), float(s)) for s, i, j in pairs[:10]])
    top_K = [(i, j) for _, i, j in pairs[:K]]
    hits = sum(1 for (i, j) in top_K if (min(i, j), max(i, j)) in pdb_pairs)
    return dict(
        K=K, hits_at_K=hits,
        precision_at_K=hits / K, recall_at_K=hits / K,
        top_pairs=[(int(i), int(j), float(s)) for s, i, j in pairs[:max(K, 10)]],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=str,
                    default="PF01817,PF01302,PF01388,PF01035,PF00366")
    ap.add_argument("--theta", type=float, default=0.8, help="Identity threshold for reweighting")
    ap.add_argument("--lam", type=float, default=0.5, help="Pseudocount strength")
    ap.add_argument("--out-dir", type=Path,
                    default=Path("results/exp2_heldout_contact_recall"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    target_families = [t.strip() for t in args.targets.split(",")]
    print(f"Loading {len(target_families)} target families ...")
    targets, masks = families_from_list(target_families, min_cherries=5,
                                          return_keep_masks=True)

    results = []
    for tf, mask in zip(targets, masks):
        # Get PDB truth in filtered indexing (same as exp2_heldout_contact_recall)
        seqs = parse_stockholm(PFAM_SEED_DIR / f"{tf.family}.sto")
        info = pdb_contacts_for_family(tf.family, seqs, distance_threshold=8.0,
                                        min_separation=4)
        orig_to_filt = -np.ones(len(mask), dtype=np.int64)
        orig_to_filt[mask] = np.arange(mask.sum())
        truth = set()
        if info:
            for (i, j) in info.contact_pairs:
                if i < len(mask) and j < len(mask):
                    fi, fj = orig_to_filt[i], orig_to_filt[j]
                    if fi >= 0 and fj >= 0:
                        truth.add((min(int(fi), int(fj)), max(int(fi), int(fj))))

        # Build the filtered MSA (same column subset training used)
        names, M = encode_msa_with_gaps(tf.family)
        if M.shape[0] == 0:
            print(f"  {tf.family}: empty MSA; skip")
            continue
        M_filt = M[:, mask]
        L_filt = M_filt.shape[1]
        print(f"\n=== {tf.family} (L_filt={L_filt}, N={len(names)}, |truth|={len(truth)}) ===")

        # Reweight
        w = reweight(M_filt, theta=args.theta)
        Meff = w.sum()
        print(f"  Meff (θ={args.theta}) = {Meff:.1f}")

        # Compute mfDCA score
        score = mfdca_couplings(M_filt, w, lam=args.lam)

        # Compare against PDB truth
        ev = evaluate_against_pdb(score, truth, L_filt, min_sep=4)
        print(f"  mfDCA top-{ev['K']} precision = {ev['precision_at_K']:.2%}  "
              f"({ev['hits_at_K']}/{ev['K']})")

        results.append(dict(
            family=tf.family, L=L_filt, N=len(names), Meff=float(Meff),
            n_truth=len(truth), **ev,
        ))

    # Summary
    print("\n\n=== mfDCA top-K precision (= recall when K=|truth|) ===")
    print(f"{'family':>10s}  {'L':>4s}  {'Meff':>7s}  {'truth':>5s}  {'hits':>5s}  {'prec':>6s}")
    for r in results:
        print(f"{r['family']:>10s}  {r['L']:>4d}  {r['Meff']:>7.1f}  "
              f"{r['n_truth']:>5d}  {r['hits_at_K']:>5d}  {r['precision_at_K']:>6.1%}")

    with open(args.out_dir / "dca_baseline.json", "w") as f:
        # strip top_pairs to keep file small
        json.dump([{k: v for k, v in r.items() if k != 'top_pairs'} for r in results], f, indent=2)


if __name__ == "__main__":
    main()
