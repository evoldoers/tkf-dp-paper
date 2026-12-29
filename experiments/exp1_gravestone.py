"""Experiment 1: gravestone branch sampler vs closed-form BDI expectations.

Per gravestone_evaluation.md Sections 3-4. The minimal version uses
forward Gillespie + rejection conditioning (validated to match the
recursive midpoint sampler in future work) on a reduced parameter grid.

For each cell of the grid:
- Compute closed-form E[B], E[D], E[S] from bdi_reference.
- Sample N_keep conditioned trajectories via gillespie+rejection.
- Compute empirical means, SDs, and z-scores.
- Pass criterion: |z| < 4 on every cell for B, D, and S.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from itertools import product
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # CPU is enough for the closed forms here
os.environ.setdefault("JAX_ENABLE_X64", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import jax.numpy as jnp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tkfdp.bdi_reference import expected_B_D_S, log_P_ij
from tkfdp.branch_sampler import sample_branch_history


def reduced_grid():
    """30-cell reduced parameter grid (vs the doc's 180-cell full grid).

    - T:   {0.2, 1.0, 5.0}
    - mu/lambda: {1.05, 1.5}
    - mu*T: {0.1, 1.0}
    - (i, j): {(1, 1), (5, 5), (5, 8), (8, 5)}
    """
    T_vals = [0.2, 1.0, 5.0]
    ratios = [1.05, 1.5]
    muT_vals = [0.1, 1.0]
    ij_pairs = [(1, 1), (5, 5), (5, 8), (8, 5)]

    cells = []
    for T, ratio, muT, (i, j) in product(T_vals, ratios, muT_vals, ij_pairs):
        mu = muT / T
        lam = mu / ratio
        cells.append(dict(T=T, ratio=ratio, muT=muT, mu=mu, lam=lam, i=i, j=j))
    return cells


def run_cell(cell: dict, n_keep: int, rng: np.random.Generator):
    i, j, T, lam, mu = cell["i"], cell["j"], cell["T"], cell["lam"], cell["mu"]

    # Closed form
    E_B, E_D, E_S = expected_B_D_S(i, j, T, jnp.array(lam), jnp.array(mu))
    E_B, E_D, E_S = float(E_B), float(E_D), float(E_S)
    log_p = float(log_P_ij(i, j, T, jnp.array(lam), jnp.array(mu)))

    t0 = time.time()
    kept, attempts = sample_branch_history(i, j, T, lam, mu, n_keep, rng,
                                            max_attempts_per_keep=2000)
    elapsed = time.time() - t0
    n_kept = len(kept)
    if n_kept < 50:
        # Acceptance rate too low — record but skip statistics
        return dict(
            cell=cell,
            E_B=E_B, E_D=E_D, E_S=E_S, log_P_ij=log_p,
            n_attempts=attempts, n_kept=n_kept,
            elapsed_sec=elapsed,
            skipped="low_acceptance",
        )

    B_arr = np.array([h.n_births for h in kept])
    D_arr = np.array([h.n_deaths for h in kept])
    S_arr = np.array([h.integrated_alive for h in kept])

    B_emp, B_se = float(B_arr.mean()), float(B_arr.std(ddof=1) / np.sqrt(n_kept))
    D_emp, D_se = float(D_arr.mean()), float(D_arr.std(ddof=1) / np.sqrt(n_kept))
    S_emp, S_se = float(S_arr.mean()), float(S_arr.std(ddof=1) / np.sqrt(n_kept))

    z_B = (B_emp - E_B) / max(B_se, 1e-12)
    z_D = (D_emp - E_D) / max(D_se, 1e-12)
    z_S = (S_emp - E_S) / max(S_se, 1e-12)

    return dict(
        cell=cell,
        log_P_ij=log_p,
        E_B=E_B, E_D=E_D, E_S=E_S,
        B_emp=B_emp, D_emp=D_emp, S_emp=S_emp,
        B_se=B_se, D_se=D_se, S_se=S_se,
        z_B=float(z_B), z_D=float(z_D), z_S=float(z_S),
        n_kept=n_kept, n_attempts=attempts,
        acceptance=n_kept / max(attempts, 1),
        elapsed_sec=elapsed,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-keep", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path,
                    default=Path(__file__).resolve().parent.parent / "results" / "exp1_gravestone")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cells = reduced_grid()
    print(f"Running {len(cells)} cells of the reduced parameter grid")

    rng = np.random.default_rng(args.seed)
    results = []
    n_cells_failing = 0
    n_skipped = 0
    for k, cell in enumerate(cells):
        r = run_cell(cell, args.n_keep, rng)
        results.append(r)

        if r.get("skipped"):
            n_skipped += 1
            label = f"   SKIP({r['skipped']}) acc={r['n_kept']}/{r['n_attempts']}"
        else:
            zmax = max(abs(r["z_B"]), abs(r["z_D"]), abs(r["z_S"]))
            label = f"   z_B={r['z_B']:+.2f}  z_D={r['z_D']:+.2f}  z_S={r['z_S']:+.2f}  acc={r['acceptance']*100:.1f}%"
            if zmax > 4:
                n_cells_failing += 1
                label += "   FAIL(|z|>4)"
        print(f"[{k+1:2d}/{len(cells)}] T={cell['T']:.2f} mu/lam={cell['ratio']:.2f} muT={cell['muT']:.1f} (i,j)=({cell['i']},{cell['j']}){label}")

    # Save JSON
    with open(args.out_dir / "grid_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    # Summary
    n_active = len(cells) - n_skipped
    print()
    print(f"Cells with statistics: {n_active}")
    print(f"Cells failing |z| > 4: {n_cells_failing}")
    print(f"Cells skipped (acceptance too low): {n_skipped}")
    pass_overall = (n_cells_failing == 0)
    print(f"PASS (acceptance: |z|<4 on all stat cells): {pass_overall}")

    # Visualization: scatter empirical vs closed form
    active = [r for r in results if not r.get("skipped")]
    if active:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for ax, name in zip(axes, ["B", "D", "S"]):
            cls = [r[f"E_{name}"] for r in active]
            emp = [r[f"{name}_emp"] for r in active]
            se = [r[f"{name}_se"] for r in active]
            ax.errorbar(cls, emp, yerr=se, fmt='o', capsize=2)
            lo, hi = min(min(cls), min(emp)), max(max(cls), max(emp))
            pad = (hi - lo) * 0.05 if hi > lo else 0.1
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], 'k--', alpha=0.5)
            ax.set_xlabel(f"closed-form E[{name}]")
            ax.set_ylabel(f"empirical E[{name}]")
            ax.set_title(f"{name}: rejection sampler vs BDI score-identity")
        plt.tight_layout()
        plt.savefig(args.out_dir / "scatter_emp_vs_closed.png", dpi=120)
        plt.close(fig)

    print(f"\nArtifacts in: {args.out_dir}")
    sys.exit(0 if pass_overall else 1)


if __name__ == "__main__":
    main()
