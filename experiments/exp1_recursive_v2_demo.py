"""Demonstrate the v2 TKF91 recursive midpoint sampler:
- Uses TKF91 alpha-beta-gamma closed form for midpoint marginals on N_a.
- No state-space truncation (handles the infinite chain exactly).
- TKF91 dynamics include the immortal link.

Validates against (a) the rejection sampler in branch_sampler.py and
(b) the closed-form E[B], E[D], E[S] expectations from bdi_reference.py.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import jax.numpy as jnp
import numpy as np

from tkfdp.bdi_reference import expected_B_D_S
from tkfdp.branch_sampler import sample_branch_history
from tkfdp.branch_sampler_recursive import sample_one_recursive


def run_cell(i: int, j: int, T: float, lam: float, mu: float, n: int = 1500):
    print(f"\n--- (i={i}, j={j}, T={T}, lam={lam}, mu={mu}) ---")
    rng_rec = np.random.default_rng(0)
    rng_rej = np.random.default_rng(1)

    # Closed form
    E_B, E_D, E_S = expected_B_D_S(i, j, T, jnp.array(lam), jnp.array(mu))
    cls = {"B": float(E_B), "D": float(E_D), "S": float(E_S)}

    # Recursive v2
    t0 = time.time()
    recs = []
    for _ in range(n):
        try:
            h = sample_one_recursive((i, j), (0.0, T), lam, mu, rng_rec,
                                         n_recurse_levels=3, base_max_attempts=80_000)
            recs.append(h)
        except RuntimeError:
            pass
    t_rec = time.time() - t0

    # Rejection reference
    t0 = time.time()
    refs, attempts = sample_branch_history(i, j, T, lam, mu, n, rng_rej, max_attempts_per_keep=2000)
    t_ref = time.time() - t0

    print(f"  recursive (v2): {t_rec:.1f}s for {len(recs)} samples")
    print(f"  rejection:      {t_ref:.1f}s for {len(refs)} samples (acc {len(refs)/attempts*100:.1f}%)")
    print(f"  closed-form: E[B]={cls['B']:.3f}  E[D]={cls['D']:.3f}  E[S]={cls['S']:.3f}")
    if not recs or not refs:
        print(f"  insufficient samples")
        return
    for name, attr in [("B", "n_births"), ("D", "n_deaths"), ("S", "integrated_alive")]:
        rec = np.array([getattr(h, attr) for h in recs])
        ref = np.array([getattr(h, attr) for h in refs])
        rec_se = rec.std(ddof=1) / np.sqrt(len(rec)) if rec.std() > 0 else 0
        ref_se = ref.std(ddof=1) / np.sqrt(len(ref)) if ref.std() > 0 else 0
        z_rec = (rec.mean() - cls[name]) / rec_se if rec_se > 0 else 0
        z_ref = (ref.mean() - cls[name]) / ref_se if ref_se > 0 else 0
        print(f"  E[{name}]: rec={rec.mean():7.3f}+/-{rec_se:.3f} (z={z_rec:+.2f})  "
              f"ref={ref.mean():7.3f}+/-{ref_se:.3f} (z={z_ref:+.2f})")


def main():
    cells = [
        (5, 5, 1.0, 0.05, 0.06),    # equilibrium-like, easy
        (5, 7, 1.0, 0.05, 0.06),    # asymmetric
        (5, 5, 5.0, 0.05, 0.06),    # longer branch
        (3, 6, 1.0, 0.05, 0.06),    # asymmetric, fewer fragments
    ]
    for c in cells:
        run_cell(*c)


if __name__ == "__main__":
    main()
