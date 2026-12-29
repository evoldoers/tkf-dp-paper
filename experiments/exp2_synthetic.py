"""Experiment 2 Layer 1: synthetic Potts H recovery.

Per pfam_evaluation.md Section 4.

1. Plant H_true with chemistry-plausible structure.
2. Simulate M cherry pair observations (start, end, t) under H_true on the
   400-state joint CTMC.
3. Fit H_hat via Adam SGD on composite log-likelihood.
4. Compare H_hat to H_true:
   - relative Frobenius error
   - Spearman correlation of upper triangles
   - precision-at-k for the top-k most negative entries

Pass criteria:
- ||H_hat - H_true||_F / ||H_true||_F < 0.10
- Spearman(off-diag entries) > 0.90
- Precision @ top-25 negative > 0.80
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Pin to GPU 1, enable x64
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import jax
import jax.numpy as jnp
import numpy as np
import scipy.stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tkfdp.composite import project_to_symmetric_zero_trace
from tkfdp.sim import planted_H_chemistry, simulate_cherries
from tkfdp.train import fit_H
from tkfdp.lg08 import ALPHA_ORDER


def upper_tri(M: np.ndarray) -> np.ndarray:
    """Off-diagonal upper-triangle entries flattened."""
    n = M.shape[0]
    iu = np.triu_indices(n, k=1)
    return M[iu]


def precision_at_topk_negative(H_hat: np.ndarray, H_true: np.ndarray, k: int) -> float:
    """Fraction of top-k most negative off-diag entries of H_true that are
    among the top-k most negative off-diag entries of H_hat.
    """
    iu = np.triu_indices(H_true.shape[0], k=1)
    true_off = H_true[iu]
    hat_off = H_hat[iu]
    true_top = set(np.argsort(true_off)[:k])
    hat_top = set(np.argsort(hat_off)[:k])
    return len(true_top & hat_top) / k


def make_corpus(H_true: np.ndarray, n_obs: int, seed: int,
                t_min: float = 0.05, t_max: float = 2.0, n_unique_t: int = 100):
    """Sample n_obs cherry observations with t drawn uniformly from a grid of
    n_unique_t distances spanning [t_min, t_max] log-uniformly.
    """
    rng = np.random.default_rng(seed)
    unique_t = np.geomspace(t_min, t_max, n_unique_t)
    t_idx = rng.integers(0, n_unique_t, size=n_obs)
    t_vals = unique_t[t_idx]
    key = jax.random.PRNGKey(seed)
    starts, ends = simulate_cherries(jnp.asarray(H_true), t_vals, key, stationary_start=True)
    obs = np.column_stack([t_idx, starts, ends]).astype(np.int64)
    return unique_t, obs


def heatmap(H: np.ndarray, title: str, path: Path, vmax: float | None = None):
    """20x20 heatmap with alphabetical row/col labels."""
    if vmax is None:
        vmax = float(np.abs(H).max())
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(H, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")
    ax.set_xticks(range(20))
    ax.set_yticks(range(20))
    ax.set_xticklabels(list(ALPHA_ORDER), fontsize=8)
    ax.set_yticklabels(list(ALPHA_ORDER), fontsize=8)
    ax.set_title(title, fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-obs", type=int, default=20000)
    ap.add_argument("--n-steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path,
                    default=Path(__file__).resolve().parent.parent / "results" / "exp2_synthetic")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("Planting H_true (chemistry-plausible)")
    H_true = planted_H_chemistry()
    H_true = project_to_symmetric_zero_trace(jnp.asarray(H_true))
    H_true_np = np.asarray(H_true)
    print(f"  ||H_true||_F = {np.linalg.norm(H_true_np):.3f}")
    print(f"  range: [{H_true_np.min():.2f}, {H_true_np.max():.2f}]")

    print(f"Simulating {args.n_obs} cherry observations under H_true")
    unique_t, obs = make_corpus(H_true_np, args.n_obs, args.seed)
    print(f"  unique t values: {len(unique_t)} from {unique_t.min():.3f} to {unique_t.max():.3f}")

    print(f"Fitting H via Adam SGD ({args.n_steps} steps, lr={args.lr})")
    res = fit_H(unique_t, obs, n_steps=args.n_steps, lr=args.lr,
                seed=args.seed, log_every=max(50, args.n_steps // 20))
    H_hat = res.H
    print(f"  Elapsed: {res.elapsed:.1f}s")

    # Evaluation
    fro_err = np.linalg.norm(H_hat - H_true_np) / np.linalg.norm(H_true_np)
    sp_corr = scipy.stats.spearmanr(upper_tri(H_hat), upper_tri(H_true_np)).statistic
    pearson = scipy.stats.pearsonr(upper_tri(H_hat), upper_tri(H_true_np)).statistic
    p10 = precision_at_topk_negative(H_hat, H_true_np, 10)
    p25 = precision_at_topk_negative(H_hat, H_true_np, 25)
    p50 = precision_at_topk_negative(H_hat, H_true_np, 50)

    metrics = dict(
        n_obs=args.n_obs,
        n_steps=args.n_steps,
        relative_frobenius=float(fro_err),
        spearman_off_diag=float(sp_corr),
        pearson_off_diag=float(pearson),
        precision_at_top10_negative=float(p10),
        precision_at_top25_negative=float(p25),
        precision_at_top50_negative=float(p50),
        elapsed_sec=float(res.elapsed),
        H_true_frobenius=float(np.linalg.norm(H_true_np)),
        H_hat_frobenius=float(np.linalg.norm(H_hat)),
    )
    print("\nResults:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # Pass criteria
    pass_fro = fro_err < 0.10
    pass_sp = sp_corr > 0.90
    pass_p25 = p25 > 0.80
    print("\nPass / fail vs pfam_evaluation.md Section 4:")
    print(f"  ||H_hat - H_true||_F / ||H_true||_F < 0.10:  {pass_fro}  ({fro_err:.4f})")
    print(f"  Spearman > 0.90:                               {pass_sp}   ({sp_corr:.4f})")
    print(f"  Precision @ top-25 negative > 0.80:            {pass_p25}  ({p25:.4f})")

    # Save artifacts
    np.save(args.out_dir / "H_true.npy", H_true_np)
    np.save(args.out_dir / "H_hat.npy", H_hat)
    with open(args.out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    vmax = float(max(np.abs(H_true_np).max(), np.abs(H_hat).max()))
    heatmap(H_true_np, "H_true (planted)", args.out_dir / "H_true.png", vmax=vmax)
    heatmap(H_hat, "H_hat (recovered)", args.out_dir / "H_hat.png", vmax=vmax)
    heatmap(H_hat - H_true_np, "H_hat - H_true (residual)",
            args.out_dir / "H_residual.png", vmax=vmax * 0.5)

    # Convergence trace
    fig, ax1 = plt.subplots(figsize=(7, 4))
    steps = np.arange(len(res.log_l_history)) * max(50, args.n_steps // 20)
    ax1.plot(steps, res.log_l_history, "b-")
    ax1.set_xlabel("SGD step")
    ax1.set_ylabel("composite log L", color="b")
    ax2 = ax1.twinx()
    ax2.plot(steps, res.H_norm_history, "r-")
    ax2.set_ylabel("||H||_F", color="r")
    plt.title("Synthetic recovery convergence")
    plt.tight_layout()
    plt.savefig(args.out_dir / "convergence.png", dpi=120)
    plt.close(fig)

    print(f"\nArtifacts in: {args.out_dir}")
    sys.exit(0 if (pass_fro and pass_sp and pass_p25) else 1)


if __name__ == "__main__":
    main()
