"""Experiment 3 final: variational ELBO via Holmes-Rubin closed form.

For each cell of the (||H||, t, endpoint) grid:
- Compute log P_exact via the 400-state generator.
- Compute HR closed-form ELBO via variational_hr (deterministic, strict).
- Compare gap distribution.

This replaces both `exp3_variational.py` (heuristic CF, NOT a bound) and
`exp3_variational_mc.py` (MC, slow + noisy). The HR closed form is the
right thing.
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
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tkfdp.lg08 import ALPHA_ORDER
from tkfdp.sim import planted_H_chemistry
from tkfdp.variational_hr import fit_constant_rate_then_elbo
from tkfdp.generator import (
    build_joint_Q, joint_stationary, symmetrize_eigh, transition_matrices,
)


def log_P_exact_pair(H: np.ndarray, x_a, x_b, t: float) -> float:
    H_j = jnp.asarray(H)
    Q = build_joint_Q(H_j)
    pi_j = joint_stationary(H_j)
    Lambda, U_sym, sqrt_pij = symmetrize_eigh(Q, pi_j)
    P = transition_matrices(jnp.array([t]), Lambda, U_sym, sqrt_pij)[0]
    return float(jnp.log(jnp.clip(P[x_a[0]*20 + x_a[1], x_b[0]*20 + x_b[1]], 1e-300, 1.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path,
                    default=Path(__file__).resolve().parent.parent / "results" / "exp3_variational_hr")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    idx = {a: i for i, a in enumerate(ALPHA_ORDER)}
    H0 = planted_H_chemistry(noise_scale=0.05, seed=11)
    H0 = (H0 + H0.T) / 2 - np.trace(H0)/20*np.eye(20)
    H0 = H0 / np.linalg.norm(H0)

    H_scales = [0.1, 0.5, 1.0, 2.0, 5.0]
    t_values = [0.1, 0.5, 1.0, 2.0, 5.0]
    endpoints = [
        ("AA->AA", (idx['A'], idx['A']), (idx['A'], idx['A'])),
        ("AA->VV", (idx['A'], idx['A']), (idx['V'], idx['V'])),
        ("KE->RD", (idx['K'], idx['E']), (idx['R'], idx['D'])),
        ("CC->SS", (idx['C'], idx['C']), (idx['S'], idx['S'])),
        ("AA->AV", (idx['A'], idx['A']), (idx['A'], idx['V'])),
    ]

    results = []
    n_total = len(H_scales) * len(t_values) * len(endpoints)
    counter = 0
    import time
    t_start = time.time()
    for s in H_scales:
        H = s * H0
        for t in t_values:
            for label, x_a, x_b in endpoints:
                counter += 1
                log_P_ex = log_P_exact_pair(H, x_a, x_b, t)
                res = fit_constant_rate_then_elbo(H, x_a, x_b, t)
                gap = log_P_ex - res["elbo"]
                results.append(dict(
                    H_scale=s, t=t, endpoint=label,
                    log_P_exact=float(log_P_ex),
                    elbo_hr=float(res["elbo"]),
                    gap_hr=float(gap),
                    KL_total=float(res["KL_total"]),
                    n_iter=int(res["n_iter"]),
                ))
    elapsed = time.time() - t_start
    print(f"\n{n_total} cells in {elapsed:.1f}s ({elapsed/n_total*1000:.1f} ms/cell)")

    with open(args.out_dir / "grid_results.json", "w") as f:
        json.dump(results, f, indent=2)

    arr = np.array([r["gap_hr"] for r in results])
    n_neg = int((arr < -1e-6).sum())
    print()
    print(f"HR ELBO gap statistics:")
    print(f"  range: [{arr.min():+.4f}, {arr.max():+.4f}]")
    print(f"  mean:  {arr.mean():+.4f}")
    print(f"  bound violations (gap < -1e-6): {n_neg} / {len(arr)}")

    # Heatmap
    H_idx = {s: i for i, s in enumerate(H_scales)}
    t_idx = {tv: i for i, tv in enumerate(t_values)}
    grid = np.zeros((len(H_scales), len(t_values)))
    for r in results:
        grid[H_idx[r["H_scale"]], t_idx[r["t"]]] += r["gap_hr"]
    grid /= len(endpoints)

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(grid, aspect="auto", origin="lower", cmap="viridis")
    ax.set_xticks(range(len(t_values))); ax.set_xticklabels([str(t) for t in t_values])
    ax.set_yticks(range(len(H_scales))); ax.set_yticklabels([str(s) for s in H_scales])
    ax.set_xlabel("t"); ax.set_ylabel("||H||_F")
    ax.set_title("Mean gap = log P_exact - ELBO_HR (closed form, strict bound)")
    plt.colorbar(im, ax=ax)
    for i in range(len(H_scales)):
        for j in range(len(t_values)):
            ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center",
                    color="white" if grid[i, j] < grid.max()*0.5 else "black", fontsize=8)
    plt.tight_layout(); plt.savefig(args.out_dir / "gap_heatmap.png", dpi=120); plt.close(fig)

    # Per-endpoint plot
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, _, _ in endpoints:
        gaps = [r["gap_hr"] for r in results if r["endpoint"] == label]
        ts = [r["t"] for r in results if r["endpoint"] == label]
        Hs = [r["H_scale"] for r in results if r["endpoint"] == label]
        ax.scatter(ts, gaps, label=label, s=15, alpha=0.6)
    ax.set_xscale("log"); ax.set_xlabel("t (log scale)"); ax.set_ylabel("gap = log P_exact - ELBO")
    ax.set_title("HR ELBO gap by (t, endpoint)")
    ax.axhline(0, color='k', linestyle='--', alpha=0.3)
    ax.legend(loc='best', fontsize=9)
    plt.tight_layout(); plt.savefig(args.out_dir / "gap_by_endpoint.png", dpi=120); plt.close(fig)

    print(f"\nArtifacts in: {args.out_dir}")


if __name__ == "__main__":
    main()
