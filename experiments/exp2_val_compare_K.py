"""Compare val LL across K=1, K=2, K=3 trained H's.

Loads trained H_pooled.npy (K=1) and H_slices.npy (K>1) plus the K-aware
val LL and reports a uniform comparison.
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
from tkfdp.val_loglik_K import val_log_likelihood_K


def to_K_slices(H: np.ndarray, K: int) -> np.ndarray:
    """If `H` is shape (20, 20), tile across K(K+1)/2 slices (K=1 baseline)."""
    if H.ndim == 2:
        K_pairs = K * (K + 1) // 2
        return np.broadcast_to(H, (K_pairs, 20, 20)).copy()
    return H


def derive_tsb_log_weights(run_dir: Path, K: int):
    """Given a TSB run dir, return log ρ from the saved trace + counts.

    Looks for trace.json keys: tsb_weights (preferred) or computes from
    class_balance + alpha_c via the Beta posterior conjugate update.
    Returns None if the run is not TSB or insufficient info is saved.
    """
    trace_path = run_dir / "trace.json"
    if not trace_path.exists():
        return None
    import json
    t = json.load(open(trace_path))
    if t.get("tsb_weights"):
        rho = np.asarray(t["tsb_weights"][-1])
        if rho.shape == (K,):
            return np.log(np.clip(rho, 1e-30, 1.0))
    # Fall back: compute ρ from final class counts and α_c
    if "class_balance" in t and "alpha_c" in t:
        counts = np.asarray(t["class_balance"][-1], dtype=np.float64)
        alpha_c = float(t["alpha_c"][-1])
        if len(counts) != K:
            return None
        beta = np.zeros(K - 1)
        cum_after = counts[::-1].cumsum()[::-1]
        for k in range(K - 1):
            a = 1.0 + counts[k]
            b = alpha_c + (cum_after[k + 1] if k + 1 < K else 0.0)
            beta[k] = a / (a + b)
        rho = np.zeros(K)
        log_remaining = 0.0
        for k in range(K - 1):
            rho[k] = beta[k] * np.exp(log_remaining)
            log_remaining += np.log1p(-beta[k])
        rho[K - 1] = np.exp(log_remaining)
        return np.log(np.clip(rho, 1e-30, 1.0))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-val-families", type=int, default=8)
    ap.add_argument("--min-cherries", type=int, default=8)
    ap.add_argument("--min-cols", type=int, default=30)
    ap.add_argument("--max-cols", type=int, default=80)
    ap.add_argument("--n-burnin", type=int, default=50)
    ap.add_argument("--n-samples", type=int, default=30)
    ap.add_argument("--dp-alpha", type=float, default=10.0)
    ap.add_argument("--alpha-c", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path,
                    default=Path("results/exp2_val_compare_K"))
    ap.add_argument("--specs", type=str, nargs="+",
                    default=[
                        "K=1:results/exp2_seed_pdb/H_pooled.npy",
                        "K=2:results/exp2_K2_pdb/H_slices.npy",
                        "K=3:results/exp2_K3_pdb/H_slices.npy",
                    ],
                    help="Format: K=<int>:<path-to-H>")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    val_fams = families_from_split(
        split_name="val", n_families=args.n_val_families,
        min_cherries=args.min_cherries, min_columns=args.min_cols,
        max_columns=args.max_cols, seed=args.seed,
        min_aa_fraction=0.0,    # match training: no global col drop
    )
    print(f"Val families: {[fc.family for fc in val_fams]}")

    # Always include K=1 zero baseline (LG08 only)
    all_results = []
    h_zero = np.zeros((20, 20))
    print(f"\n=== K=1 LG08 baseline (H=0) ===")
    H_slices = to_K_slices(h_zero, 1)
    total, per_fam = val_log_likelihood_K(
        H_slices, 1, val_fams,
        n_burnin=args.n_burnin, n_samples=args.n_samples,
        dp_alpha=args.dp_alpha, alpha_c=args.alpha_c,
        seed=args.seed, verbose=True,
    )
    all_results.append(dict(label="K=1 zero", K=1, total_mean=total,
                              per_family=[r.__dict__ for r in per_fam]))

    for spec in args.specs:
        K_str, path = spec.split(":", 1)
        K = int(K_str.lstrip("K="))
        if not Path(path).exists():
            print(f"WARN: missing {path}; skipping")
            continue
        H = np.load(path)
        H_slices = to_K_slices(H, K)
        norms = [float(np.linalg.norm(H_slices[k])) for k in range(H_slices.shape[0])]
        # If a corresponding trace.json indicates TSB, pick up stick weights
        run_dir = Path(path).parent
        tsb_log_w = derive_tsb_log_weights(run_dir, K)
        if tsb_log_w is not None:
            rho = np.exp(tsb_log_w)
            print(f"\n=== K={K}, TSB H from {path}  ρ={[round(r, 3) for r in rho.tolist()]} ===")
            print(f"    slice norms: {[f'{n:.1f}' for n in norms]}")
        else:
            print(f"\n=== K={K}, H from {path} (slice norms: {[f'{n:.1f}' for n in norms]}) ===")
        total, per_fam = val_log_likelihood_K(
            H_slices, K, val_fams,
            n_burnin=args.n_burnin, n_samples=args.n_samples,
            dp_alpha=args.dp_alpha, alpha_c=args.alpha_c,
            seed=args.seed, verbose=True,
            tsb_log_weights=tsb_log_w,
        )
        all_results.append(dict(label=f"K={K}: {path}", K=K, total_mean=total,
                                  is_tsb=tsb_log_w is not None,
                                  per_family=[r.__dict__ for r in per_fam]))

    print("\n\n=== Val LL comparison (mean log p(D | z, c, H)) ===")
    for r in all_results:
        print(f"  {r['label']:>50s}  total={r['total_mean']:11.2f}")

    with open(args.out_dir / "results.json", "w") as f:
        json.dump(all_results, f, indent=2)


if __name__ == "__main__":
    main()
