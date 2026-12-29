"""Side-by-side comparison of ELBO vs exact training at K_c=1.

Loads the trained Potts atoms + per-class pi from the two long anchor
runs, and:
  1. Reports max abs diff and Pearson correlation between H_elbo and
     H_exact.
  2. Lists the top-N most-negative (most-favored) AA-pairs in each.
  3. Reports val log-likelihood on a held-out family set, both via the
     EXACT 400-state path (the only honest validation metric — never
     use ELBO for validation).

Usage:
  python3 experiments/exp2_compare_elbo_vs_exact.py \
      --elbo-run results/exp2_v2_K1_anchor_long_elbo \
      --exact-run results/exp2_v2_K1_anchor_long_exact \
      --n-val-families 8 --n-burnin 50 --n-samples 30
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PARENT, "src"))

from tkfdp.partition_K import FamilyKState
from tkfdp.pfam_data import families_from_list
from tkfdp.potts_dp import PottsDPState
from tkfdp.svi import SVIState
from tkfdp.val_loglik_v2 import val_log_likelihood


AA_LETTERS = list("ARNDCQEGHILKMFPSTWYV")


def load_state(run_dir: Path) -> tuple[SVIState, dict]:
    cfg = json.load(open(run_dir / "config.json"))
    pi_class = np.load(run_dir / "pi_class.npy")
    atoms = np.load(run_dir / "potts_atoms.npy")
    assignments = np.load(run_dir / "potts_assignments.npy")
    K_c = pi_class.shape[0]

    iu = np.triu_indices(K_c)
    counts = np.bincount(assignments[iu], minlength=int(atoms.shape[0]))
    state = SVIState(
        K_c=K_c, A=20,
        pi_class=pi_class,
        eta_per_msa=[],
        states_per_msa=[],
        kappa_pi=cfg.get("kappa_pi", 4.0),
        a_eta=cfg.get("a_eta", 2.0),
        b_eta=cfg.get("b_eta", 2.0),
        alpha_c=cfg.get("alpha_c", 10.0),
        potts_dp=PottsDPState(
            K_c=K_c, A=20, atoms=atoms,
            assignments=assignments, counts=counts,
            alpha_H=cfg.get("alpha_H", 1.0),
            mu_prior=np.zeros((20, 20)),
            tau_prior=np.full((20, 20), 4.0),
        ),
    )
    return state, cfg


def report_atom(name: str, H: np.ndarray, top_n: int = 15):
    print(f"\n=== {name}: H atom (K_H=1, A=20) ===")
    print(f"  shape: {H.shape}, ||H||_F = {np.linalg.norm(H):.3f}")
    print(f"  min = {H.min():+.3f}  max = {H.max():+.3f}  "
            f"mean = {H.mean():+.3f}  std = {H.std():.3f}")
    # most-negative (most-favored) pairs
    H_off = H.copy()
    np.fill_diagonal(H_off, np.inf)
    flat = H_off.flatten()
    idx_sorted = np.argsort(flat)[:top_n]
    print(f"  top {top_n} most-favored pairs (smaller H = more favored):")
    for ii, idx in enumerate(idx_sorted):
        a, b = idx // 20, idx % 20
        print(f"    {ii+1:2d}. {AA_LETTERS[a]}{AA_LETTERS[b]}  H = {H[a, b]:+.3f}")


def compare(H1: np.ndarray, H2: np.ndarray, n1: str, n2: str):
    print(f"\n=== {n1} vs {n2} comparison ===")
    diff = H1 - H2
    print(f"  max abs diff: {np.abs(diff).max():.3f}")
    print(f"  mean abs diff: {np.abs(diff).mean():.3f}")
    print(f"  Pearson r:    {np.corrcoef(H1.flatten(), H2.flatten())[0, 1]:+.4f}")
    print(f"  ||{n1}|| - ||{n2}|| = "
            f"{np.linalg.norm(H1) - np.linalg.norm(H2):+.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--elbo-run", type=Path, required=True)
    ap.add_argument("--exact-run", type=Path, required=True)
    ap.add_argument("--n-val-families", type=int, default=8)
    ap.add_argument("--n-burnin", type=int, default=50)
    ap.add_argument("--n-samples", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top-n", type=int, default=15)
    ap.add_argument("--skip-val", action="store_true")
    args = ap.parse_args()

    elbo_state, elbo_cfg = load_state(args.elbo_run)
    exact_state, exact_cfg = load_state(args.exact_run)

    print(f"ELBO run: {args.elbo_run}  (use_elbo = {elbo_cfg.get('use_elbo', '?')})")
    print(f"Exact run: {args.exact_run}")

    H_e = elbo_state.potts_dp.atoms[0]
    H_x = exact_state.potts_dp.atoms[0]
    report_atom("ELBO", H_e, top_n=args.top_n)
    report_atom("Exact", H_x, top_n=args.top_n)
    compare(H_e, H_x, "ELBO", "Exact")

    # pi comparison
    print("\n=== pi_class[0] (per-AA stationary) ===")
    pi_e = elbo_state.pi_class[0]
    pi_x = exact_state.pi_class[0]
    print(f"  max abs diff: {np.abs(pi_e - pi_x).max():.4f}")
    print(f"  ELBO:  {[f'{x:.3f}' for x in pi_e]}")
    print(f"  Exact: {[f'{x:.3f}' for x in pi_x]}")

    if args.skip_val:
        return

    # Pull val families. Exclude the train families from the val pool.
    all_train = set(elbo_cfg["families"].split(",")) | set(exact_cfg["families"].split(","))
    seed_dir = Path("data/pfam_full_processed/data/pfam/seed")
    val_pool = []
    for f in sorted(seed_dir.glob("*.sto")):
        fam = f.stem
        if fam in all_train:
            continue
        val_pool.append(fam)
        if len(val_pool) >= args.n_val_families:
            break
    print(f"\nVal families: {val_pool}")

    val_fcs = families_from_list(val_pool, min_cherries=8, min_aa_fraction=0.0)

    print("\n=== Val LL via exact 400-state path ===")
    print("ELBO-trained:")
    score_e, _ = val_log_likelihood(
        elbo_state, val_fcs, n_burnin=args.n_burnin, n_samples=args.n_samples,
        seed=args.seed, verbose=True
    )
    print(f"  TOTAL: {score_e:.2f}")
    print("Exact-trained:")
    score_x, _ = val_log_likelihood(
        exact_state, val_fcs, n_burnin=args.n_burnin, n_samples=args.n_samples,
        seed=args.seed, verbose=True
    )
    print(f"  TOTAL: {score_x:.2f}")
    print(f"\nDelta (ELBO - exact): {score_e - score_x:+.2f}")


if __name__ == "__main__":
    main()
