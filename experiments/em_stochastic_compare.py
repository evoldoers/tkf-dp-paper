"""Stress-comparison of stochastic vs soft EM on the column → site-class
warmup.

Re-runs the OLD stochastic E-step (Categorical sample of c_s per column,
then M-step) for N_seeds different RNG seeds, computes the marginal
training log-likelihood at convergence, and reports side-by-side with
the recent multi-seed soft EM run.

Two flavors of init:
- 'lg08': all pi_class[c] = pi_LG08 (matches the original stochastic
   EM run from before; symmetry breaks via Categorical noise in iter 1).
- 'dirichlet': pi_class[c] ~ Dir(kappa * pi_bar) per class (matches the
   current soft-EM init).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PARENT, "src"))

import jax
import jax.numpy as jnp

from tkfdp.lg08 import PI_LG08
from tkfdp.pfam_data_fast import families_from_processed
from tkfdp.tsb import stick_to_weights, update_betas_from_counts


def stochastic_em(N_total, K_c, A, kappa_pi, pi_bar, alpha_c,
                     n_iters, rng, init='lg08', tol=1e-5):
    """Stochastic EM with Categorical-sample E-step. Returns log_lik at
    last iter + entropies + soft counts at convergence."""
    if init == 'lg08':
        pi = np.tile(pi_bar[None, :], (K_c, 1))
    elif init == 'dirichlet':
        init_alpha = kappa_pi * pi_bar
        pi = np.stack([rng.dirichlet(init_alpha) for _ in range(K_c)], axis=0)
    else:
        raise ValueError(init)
    rho = np.full(K_c, 1.0 / K_c)
    N_total_np = np.asarray(N_total)
    L_total = N_total_np.shape[0]
    prior_alpha = kappa_pi * pi_bar

    for it in range(n_iters):
        log_pi = np.log(np.clip(pi, 1e-12, None))
        log_rho = np.log(np.clip(rho, 1e-12, None))
        log_post = N_total_np @ log_pi.T + log_rho[None, :]
        # Sample c_s ~ Categorical per column (vectorized via Gumbel-max).
        gumbel = rng.gumbel(size=log_post.shape)
        cs = np.argmax(log_post + gumbel, axis=-1)
        # M-step from hard counts.
        n_per_class = np.zeros((K_c, A))
        class_counts = np.bincount(cs, minlength=K_c)
        for c in range(K_c):
            mask = (cs == c)
            if mask.any():
                n_per_class[c] = N_total_np[mask].sum(axis=0)
        new_pi = np.zeros((K_c, A))
        for c in range(K_c):
            post = prior_alpha + n_per_class[c]
            new_pi[c] = post / post.sum()
        delta_l1 = float(np.max(np.abs(new_pi - pi).sum(axis=-1)))
        pi = new_pi
        new_betas = update_betas_from_counts(
            class_counts.astype(np.float64), alpha_c,
            rng=rng, mode='sample',
        )
        rho = stick_to_weights(new_betas)
        # Compute marginal log-lik (same formula as soft EM):
        # log p(data) = Σ_s logsumexp_c [log_rho[c] + ns[s] @ log_pi[c, :]]
        log_pi_new = np.log(np.clip(pi, 1e-12, None))
        log_rho_new = np.log(np.clip(rho, 1e-12, None))
        log_post_new = N_total_np @ log_pi_new.T + log_rho_new[None, :]
        # Stable logsumexp
        m = log_post_new.max(axis=-1, keepdims=True)
        log_lik = float((m.squeeze(-1) + np.log(np.exp(log_post_new - m).sum(axis=-1))).sum())
        if delta_l1 < tol:
            break
    entropies = [-float((p * np.log2(np.clip(p, 1e-12, None))).sum())
                    for p in pi]
    return dict(
        log_lik=log_lik, n_iters=it + 1, pi=pi, rho=rho,
        soft_counts=class_counts.tolist(), entropies=entropies,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", type=Path,
                       default=Path("data/pfam_processed_top1000"))
    ap.add_argument("--n-families", type=int, default=1000)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--n-iters", type=int, default=500)
    ap.add_argument("--init", choices=['lg08', 'dirichlet'], default='lg08')
    ap.add_argument("--kappa-pi", type=float, default=4.0)
    ap.add_argument("--alpha-c", type=float, default=10.0)
    args = ap.parse_args()

    print(f"Loading {args.n_families} families from {args.processed_dir} ...")
    fcs = families_from_processed(args.processed_dir, n_families=args.n_families,
                                       min_cherries=2)
    print(f"  Loaded {len(fcs)} families "
            f"({sum(fc.n_cherries for fc in fcs)} cherries, "
            f"{sum(fc.L for fc in fcs)} columns)")

    A = 20
    GAP = 20
    fam_ns = []
    for fc in fcs:
        L = fc.L
        ba = fc.both_aa_mask()
        aa_a = np.minimum(fc.aa_a.astype(np.int64), 19)
        aa_b = np.minimum(fc.aa_b.astype(np.int64), 19)
        ns = np.zeros((L, A), dtype=np.int64)
        for s in range(L):
            v = ba[:, s]
            if not v.any(): continue
            for col_arr in (aa_a, aa_b):
                np.add.at(ns[s], col_arr[v, s], 1)
        fam_ns.append(ns)
    N_total = np.concatenate(fam_ns, axis=0)
    print(f"  N_total shape: {N_total.shape}")

    pi_bar = np.asarray(PI_LG08)

    print(f"\n=== Stochastic EM, {args.n_seeds} seeds, init={args.init}, "
            f"max {args.n_iters} iters ===")
    import time
    results = []
    for seed_idx in range(args.n_seeds):
        rng = np.random.default_rng(1000 + seed_idx)
        t0 = time.time()
        r = stochastic_em(
            N_total, K_c=args.K, A=A, kappa_pi=args.kappa_pi,
            pi_bar=pi_bar, alpha_c=args.alpha_c,
            n_iters=args.n_iters, rng=rng, init=args.init,
        )
        r['time_s'] = time.time() - t0
        r['seed_idx'] = seed_idx
        results.append(r)
        print(f"  seed {seed_idx}: converged in {r['n_iters']} iters "
                f"({r['time_s']:.1f}s), log_lik={r['log_lik']:.1f}, "
                f"entropies={[f'{e:.3f}' for e in r['entropies']]}, "
                f"counts={r['soft_counts']}")

    print(f"\n=== Ranking by training log-lik ===")
    ranking = sorted(results, key=lambda r: -r['log_lik'])
    for r in ranking:
        print(f"  seed {r['seed_idx']}: log_lik={r['log_lik']:.1f}, "
                f"entropies={[f'{e:.3f}' for e in r['entropies']]}")
    best = ranking[0]
    worst = ranking[-1]
    print(f"\n  Range: best - worst = {best['log_lik'] - worst['log_lik']:.1f} nats")


if __name__ == "__main__":
    main()
