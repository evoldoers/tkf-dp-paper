"""Compare trained H's on a held-out val set via the val LL estimator.

Loads pre-trained H_pooled.npy from earlier α-sweep runs (trained on the
12-family train-split corpus) and scores each on N val families using
partition Gibbs MCMC.

Reports mean / lse / best log-likelihood per H for downstream comparison.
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

from tkfdp.pfam_data import families_from_split
from tkfdp.val_loglik import val_log_likelihood


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-val-families", type=int, default=8)
    ap.add_argument("--min-cherries", type=int, default=8)
    ap.add_argument("--min-cols", type=int, default=30)
    ap.add_argument("--max-cols", type=int, default=80)
    ap.add_argument("--n-burnin", type=int, default=50)
    ap.add_argument("--n-samples", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path,
                    default=Path(__file__).resolve().parent.parent / "results" / "exp2_val_compare")
    ap.add_argument("--h-files", type=str, nargs="+",
                    default=[
                        "results/exp2_pfam_alpha_sweep/alpha_1_K_1/H_pooled.npy",
                        "results/exp2_pfam_alpha_sweep/alpha_3_K_1/H_pooled.npy",
                        "results/exp2_pfam_alpha_sweep/alpha_10_K_1/H_pooled.npy",
                        "results/exp2_pfam_alpha_sweep/alpha_30_K_1/H_pooled.npy",
                        "results/exp2_pfam_alpha_sweep/alpha_1_K_4/H_pooled.npy",
                    ])
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.n_val_families} val families ...")
    val_fams = families_from_split(
        split_name="val", n_families=args.n_val_families,
        min_cherries=args.min_cherries, min_columns=args.min_cols,
        max_columns=args.max_cols, seed=args.seed,
    )
    print(f"  Got {len(val_fams)} val families:")
    for fc in val_fams:
        print(f"    {fc.family}: L={fc.L}, cherries={fc.n_cherries}")

    # Also include H = 0 as the LG08-only baseline (no coupling)
    h_specs = [("H_zero (LG08 baseline)", np.zeros((20, 20)))]
    for hf in args.h_files:
        if not Path(hf).exists():
            print(f"WARN: missing {hf}, skipping")
            continue
        H = np.load(hf)
        h_specs.append((hf, H))

    results = []
    for label, H in h_specs:
        print(f"\n=== {label} (||H||_F = {np.linalg.norm(H):.2f}) ===")
        total, per_fam = val_log_likelihood(
            H, val_fams,
            n_burnin=args.n_burnin, n_samples=args.n_samples,
            dp_alpha=1.0, init_pair_fraction=0.4,
            seed=args.seed, verbose=True,
        )
        # Aggregate the three score variants
        sum_lse = sum(r.score_logsumexp for r in per_fam)
        sum_best = sum(r.score_best for r in per_fam)
        print(f"  Total mean-LL across val: {total:.2f}")
        print(f"  Total lse-LL  across val: {sum_lse:.2f}")
        print(f"  Total best-LL across val: {sum_best:.2f}")
        results.append(dict(
            label=label, H_norm=float(np.linalg.norm(H)),
            total_mean=total, total_lse=sum_lse, total_best=sum_best,
            per_family=[dict(family=r.family, mean=r.score_mean, lse=r.score_logsumexp,
                              best=r.score_best, pairs=r.n_pairs_mean)
                        for r in per_fam],
        ))

    with open(args.out_dir / "val_ll_comparison.json", "w") as f:
        json.dump(results, f, indent=2)

    # Summary table
    print("\n\n=== Val LL comparison ===")
    print(f"{'H':>50s}  {'||H||':>7s}  {'mean':>10s}  {'lse':>10s}  {'best':>10s}")
    for r in results:
        print(f"{r['label']:>50s}  {r['H_norm']:>7.2f}  {r['total_mean']:>10.1f}  "
              f"{r['total_lse']:>10.1f}  {r['total_best']:>10.1f}")


if __name__ == "__main__":
    main()
