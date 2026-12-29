"""Val LL comparison across SVI v2 trained outputs.

Loads the trained outputs (pi_class, potts atoms + assignments,
hyperparams) from a v2 SVI run and reports val LL on a fresh val set.
Builds a transient SVIState in memory from the saved arrays, runs
val_log_likelihood on each.

Example:
  python3 experiments/exp2_val_compare_v2.py \
      --runs results/exp2_v2_K1_6fam results/exp2_v2_K2_pdb_6fam \
              results/exp2_v2_K3_noCRP_6fam \
      --n-val-families 8 --n-burnin 50 --n-samples 30
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("JAX_ENABLE_X64", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from tkfdp.partition_K import init_random_K
from tkfdp.pfam_data import families_from_split
from tkfdp.potts_dp import PottsDPState
from tkfdp.svi import SVIState
from tkfdp.val_loglik_v2 import val_log_likelihood


def load_svi_state(run_dir: Path) -> SVIState:
    """Reconstruct SVIState from a saved exp2_pfam_v2 run directory."""
    config = json.load(open(run_dir / "config.json"))
    pi_class = np.load(run_dir / "pi_class.npy")
    atoms = np.load(run_dir / "potts_atoms.npy")
    assignments = np.load(run_dir / "potts_assignments.npy")
    K_c = pi_class.shape[0]
    counts = np.bincount(assignments[np.triu_indices(K_c)].flatten(),
                          minlength=atoms.shape[0])
    potts_dp = PottsDPState(
        K_c=K_c, A=20, atoms=atoms, assignments=assignments,
        counts=counts, alpha_H=float(config.get('alpha_H', 1.0)),
        mu_prior=np.zeros((20, 20)),
        tau_prior=np.full((20, 20), 4.0),
    )
    return SVIState(
        K_c=K_c, A=20, pi_class=pi_class, potts_dp=potts_dp,
        states_per_msa=[],   # not needed for val
        eta_per_msa=[],
        a_eta=float(config.get('a_eta', 2.0)),
        b_eta=float(config.get('b_eta', 2.0)),
        kappa_pi=float(config.get('kappa_pi', 4.0)),
        alpha_c=float(config.get('alpha_c', 1.0)),
        alpha_H=float(config.get('alpha_H', 1.0)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=Path, required=True,
                    help="One or more SVI v2 run dirs.")
    ap.add_argument("--n-val-families", type=int, default=8)
    ap.add_argument("--min-cherries", type=int, default=8)
    ap.add_argument("--min-cols", type=int, default=30)
    ap.add_argument("--max-cols", type=int, default=80)
    ap.add_argument("--min-aa-fraction", type=float, default=0.0)
    ap.add_argument("--n-burnin", type=int, default=50)
    ap.add_argument("--n-samples", type=int, default=30)
    ap.add_argument("--dp-alpha", type=float, default=10.0)
    ap.add_argument("--alpha-c", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path,
                    default=Path("results/exp2_val_compare_v2"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    val_fams = families_from_split(
        split_name="val", n_families=args.n_val_families,
        min_cherries=args.min_cherries, min_columns=args.min_cols,
        max_columns=args.max_cols, seed=args.seed,
        min_aa_fraction=args.min_aa_fraction,
    )
    print(f"Val families ({len(val_fams)}): {[fc.family for fc in val_fams]}")

    results = []
    for run_dir in args.runs:
        if not (run_dir / "pi_class.npy").exists():
            print(f"WARN: {run_dir} missing trained outputs; skipping")
            continue
        state = load_svi_state(run_dir)
        print(f"\n=== {run_dir} (K_c={state.K_c}, K_H={state.potts_dp.atoms.shape[0]}) ===")
        total, per_fam = val_log_likelihood(
            state, val_fams,
            n_burnin=args.n_burnin, n_samples=args.n_samples,
            dp_alpha=args.dp_alpha, alpha_c=args.alpha_c,
            seed=args.seed, verbose=True,
        )
        sum_lse = sum(r.score_logsumexp for r in per_fam)
        sum_best = sum(r.score_best for r in per_fam)
        print(f"  total mean LL: {total:.2f}")
        print(f"  total lse  LL: {sum_lse:.2f}")
        print(f"  total best LL: {sum_best:.2f}")
        results.append(dict(
            run=str(run_dir), K_c=state.K_c,
            K_H=int(state.potts_dp.atoms.shape[0]),
            total_mean=total, total_lse=sum_lse, total_best=sum_best,
            per_family=[dict(family=r.family, mean=r.score_mean,
                              lse=r.score_logsumexp, best=r.score_best,
                              pairs_mean=r.n_pairs_mean,
                              class_balance=r.class_balance_mean)
                        for r in per_fam],
        ))

    print("\n\n=== Val LL summary ===")
    print(f"{'run':>50s}  {'K_c':>4s}  {'K_H':>4s}  {'mean':>10s}  {'lse':>10s}  {'best':>10s}")
    for r in results:
        print(f"{r['run']:>50s}  {r['K_c']:>4d}  {r['K_H']:>4d}  "
                f"{r['total_mean']:>10.1f}  {r['total_lse']:>10.1f}  {r['total_best']:>10.1f}")

    with open(args.out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
