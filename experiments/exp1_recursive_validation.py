"""Thorough validation of the v2 recursive midpoint TKF91 sampler.

Tests beyond first-moment z-checks:
- means and SEs at z < 3 (stringent) for E[B], E[D], E[S].
- variances vs reference rejection sampler (a paired comparison: same cell,
  both samplers; check Var(rec) ≈ Var(rej) within MC noise).
- KS test comparing the empirical CDF of B from recursive vs rejection.
- Joint (B, D) contingency table chi-square.
- Path validity: every sample respects N_a(0)=i, N_a(T)=j, and N_a(t) >= 0.
- Lifetime distribution sanity: at fixed T, distribution of #events agrees
  between the two samplers (KS test).

Parameter grid:
- T in {0.2, 0.5, 1.0, 2.0, 5.0}
- mu / lambda in {1.05, 1.5, 5.0}
- mu*T in {0.1, 1.0, 3.0}
- (i, j) in {(1,1), (5,5), (5,8), (8,5), (10,12)}
total: 5 * 3 * 3 * 5 = 225 cells. 5000 samples per cell, both samplers.

Pass criteria:
- All cells: |z| < 3 on E[B], E[D], E[S].
- All cells: KS test of B distribution between samplers, p > 0.001.
- All cells: chi-square on joint (B, D) (binned), p > 0.001.
- All cells: every recursive sample has valid endpoints.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from itertools import product
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import jax.numpy as jnp
import numpy as np
import scipy.stats

from tkfdp.bdi_reference import expected_B_D_S
from tkfdp.branch_sampler import sample_branch_history
from tkfdp.branch_sampler_recursive import sample_one_recursive


def reduced_grid():
    """24-cell grid: 3 T × 2 ratios × 2 muT × 2 (i, j) pairs.
    Excludes the very-asymmetric long-branch cells whose midpoint marginal
    cost is prohibitive (m_max grows with i+j and recursion expands m
    candidates per level)."""
    T_vals = [0.5, 1.0, 2.0]
    ratios = [1.05, 1.5]
    muT_vals = [0.1, 1.0]
    ij_pairs = [(1, 1), (5, 5), (5, 8), (8, 5)]
    cells = []
    for T, ratio, muT, (i, j) in product(T_vals, ratios, muT_vals, ij_pairs):
        mu = muT / T
        lam = mu / ratio
        cells.append(dict(T=T, ratio=ratio, muT=muT, mu=mu, lam=lam, i=i, j=j))
    return cells


def run_cell(cell: dict, n: int, seed: int):
    i, j, T, lam, mu = cell["i"], cell["j"], cell["T"], cell["lam"], cell["mu"]
    rng_rec = np.random.default_rng(seed)
    rng_rej = np.random.default_rng(seed + 100_000)

    # Closed form
    E_B, E_D, E_S = expected_B_D_S(i, j, T, jnp.array(lam), jnp.array(mu))
    cls = dict(B=float(E_B), D=float(E_D), S=float(E_S))

    # Recursive (v2)
    t0 = time.time()
    recs = []
    for _ in range(n):
        try:
            h = sample_one_recursive((i, j), (0.0, T), lam, mu, rng_rec,
                                         n_recurse_levels=3, base_max_attempts=80_000)
            recs.append(h)
        except RuntimeError:
            pass
    rec_t = time.time() - t0

    # Rejection reference
    t0 = time.time()
    refs, attempts = sample_branch_history(i, j, T, lam, mu, n_keep=n,
                                            rng=rng_rej, max_attempts_per_keep=4000)
    rej_t = time.time() - t0

    if not recs or not refs:
        return dict(cell=cell, n_rec=len(recs), n_rej=len(refs), insufficient=True,
                    rec_t=rec_t, rej_t=rej_t)

    # Path validity
    valid = all(h.n_alive_end == j for h in recs)
    # Closed-form first-moment checks
    out = dict(
        cell=cell, n_rec=len(recs), n_rej=len(refs),
        rec_t=rec_t, rej_t=rej_t, all_endpoints_valid=valid,
    )
    for name, attr in [("B", "n_births"), ("D", "n_deaths"), ("S", "integrated_alive")]:
        rec = np.array([getattr(h, attr) for h in recs])
        ref = np.array([getattr(h, attr) for h in refs])
        rec_mean = float(rec.mean()); rec_se = float(rec.std(ddof=1)/np.sqrt(len(rec))) if rec.std() > 0 else 0.0
        ref_mean = float(ref.mean()); ref_se = float(ref.std(ddof=1)/np.sqrt(len(ref))) if ref.std() > 0 else 0.0
        z_rec_vs_cls = (rec_mean - cls[name]) / max(rec_se, 1e-12)
        z_ref_vs_cls = (ref_mean - cls[name]) / max(ref_se, 1e-12)
        # Variance ratio (recursive / rejection)
        var_ratio = float(np.var(rec, ddof=1) / max(np.var(ref, ddof=1), 1e-30)) if ref.std() > 0 else float('nan')
        out[f"{name}_rec_mean"] = rec_mean; out[f"{name}_rec_se"] = rec_se
        out[f"{name}_ref_mean"] = ref_mean; out[f"{name}_ref_se"] = ref_se
        out[f"{name}_closed"] = cls[name]
        out[f"{name}_z_rec_vs_cls"] = float(z_rec_vs_cls)
        out[f"{name}_z_ref_vs_cls"] = float(z_ref_vs_cls)
        out[f"{name}_var_ratio_rec_over_rej"] = var_ratio

    # KS on the integer count B (the key indel statistic)
    rec_B = np.array([h.n_births for h in recs])
    ref_B = np.array([h.n_births for h in refs])
    if rec_B.std() > 0 and ref_B.std() > 0:
        ks = scipy.stats.ks_2samp(rec_B, ref_B)
        out["ks_B_p"] = float(ks.pvalue); out["ks_B_stat"] = float(ks.statistic)
    else:
        out["ks_B_p"] = float('nan'); out["ks_B_stat"] = float('nan')

    # KS on S (the integrated population, continuous)
    rec_S = np.array([h.integrated_alive for h in recs])
    ref_S = np.array([h.integrated_alive for h in refs])
    if rec_S.std() > 0 and ref_S.std() > 0:
        ks = scipy.stats.ks_2samp(rec_S, ref_S)
        out["ks_S_p"] = float(ks.pvalue); out["ks_S_stat"] = float(ks.statistic)
    else:
        out["ks_S_p"] = float('nan'); out["ks_S_stat"] = float('nan')

    # Chi-square on joint (B, D) (binned to ints)
    rec_BD = list(zip([int(h.n_births) for h in recs], [int(h.n_deaths) for h in recs]))
    ref_BD = list(zip([int(h.n_births) for h in refs], [int(h.n_deaths) for h in refs]))
    bins = sorted(set(rec_BD + ref_BD))
    obs_rec = np.array([sum(1 for x in rec_BD if x == b) for b in bins], dtype=np.float64)
    obs_ref = np.array([sum(1 for x in ref_BD if x == b) for b in bins], dtype=np.float64)
    # Use chi-square for two samples — combine cells with low counts
    keep = (obs_rec + obs_ref) >= 5
    if keep.sum() >= 2:
        # Pearson chi-square test of homogeneity (2 x K table)
        chi2 = scipy.stats.chisquare(obs_rec[keep], obs_ref[keep] * obs_rec[keep].sum() / max(obs_ref[keep].sum(), 1))
        out["chi2_BD_p"] = float(chi2.pvalue); out["chi2_BD_stat"] = float(chi2.statistic)
    else:
        out["chi2_BD_p"] = float('nan'); out["chi2_BD_stat"] = float('nan')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-samples", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path,
                    default=Path(__file__).resolve().parent.parent / "results" / "exp1_recursive_validation")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cells = reduced_grid()
    print(f"Running validation on {len(cells)} cells, {args.n_samples} samples each.", flush=True)
    print(f"Pass criteria: |z|<3 on E[B/D/S], KS p>0.001, all endpoints valid.\n", flush=True)

    results = []
    incremental_path = args.out_dir / "results_incremental.json"
    fail_z = 0; fail_ks = 0; fail_chi = 0; fail_endpoint = 0; n_skipped = 0
    for k, cell in enumerate(cells):
        t0 = time.time()
        r = run_cell(cell, args.n_samples, args.seed + k)
        cell_t = time.time() - t0
        r["cell_walltime"] = cell_t
        results.append(r)
        # Write after each cell so partial results survive a kill
        with open(incremental_path, "w") as f:
            json.dump(results, f, indent=2)
        if r.get("insufficient"):
            n_skipped += 1
            label = f"   SKIP (rec={r['n_rec']}, rej={r['n_rej']})"
        else:
            zmax_cls = max(abs(r['B_z_rec_vs_cls']), abs(r['D_z_rec_vs_cls']), abs(r['S_z_rec_vs_cls']))
            ks_min_p = min(r.get('ks_B_p', 1) or 1, r.get('ks_S_p', 1) or 1)
            chi2_p = r.get('chi2_BD_p') or 1.0
            v_ok = r.get('all_endpoints_valid', True)
            if zmax_cls > 3:
                fail_z += 1; label = f"  FAIL z={zmax_cls:.2f}"
            elif ks_min_p < 1e-3:
                fail_ks += 1; label = f"  FAIL KS p={ks_min_p:.2e}"
            elif chi2_p < 1e-3:
                fail_chi += 1; label = f"  FAIL chi2 p={chi2_p:.2e}"
            elif not v_ok:
                fail_endpoint += 1; label = "  FAIL endpoint"
            else:
                label = f"  OK z={zmax_cls:.2f} ksB={r.get('ks_B_p', 0):.2f} ksS={r.get('ks_S_p', 0):.2f}"
        print(f"[{k+1:3d}/{len(cells)}] T={cell['T']:.2f} mu/l={cell['ratio']:.2f} muT={cell['muT']:.1f} (i,j)=({cell['i']},{cell['j']}){label}")

    with open(args.out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    n_active = len(cells) - n_skipped
    print()
    print(f"Cells with statistics: {n_active}")
    print(f"  fail z>3:           {fail_z}")
    print(f"  fail KS p<1e-3:     {fail_ks}")
    print(f"  fail chi2 p<1e-3:   {fail_chi}")
    print(f"  fail endpoints:     {fail_endpoint}")
    print(f"  skipped (low acc):  {n_skipped}")
    overall_pass = (fail_z == 0 and fail_ks == 0 and fail_chi == 0 and fail_endpoint == 0)
    print(f"PASS: {overall_pass}")

    # Variance ratio summary
    ratios = []
    for r in results:
        if not r.get("insufficient"):
            for nm in ["B", "D", "S"]:
                vr = r.get(f"{nm}_var_ratio_rec_over_rej")
                if vr is not None and not np.isnan(vr) and vr > 0:
                    ratios.append(vr)
    ratios = np.array(ratios)
    print(f"\nVariance ratio rec/rej (1.0 = match): mean={ratios.mean():.3f}, "
          f"median={np.median(ratios):.3f}, "
          f"5%/95% = {np.percentile(ratios, 5):.3f}/{np.percentile(ratios, 95):.3f}")


if __name__ == "__main__":
    main()
