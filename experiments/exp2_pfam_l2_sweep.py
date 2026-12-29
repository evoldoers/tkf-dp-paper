"""Investigate the Pfam selection-feedback bias: does stronger L2 control
||H||_F drift, or is it a small-dataset issue that bigger data fixes?

Sweeps L2 strength on the same 12-family corpus, then optionally re-runs
with a larger family set at the best L2.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np


def run_one(n_families: int, l2: float, n_outer: int, lr: float,
            init_pair_fraction: float, seed: int, out_subdir: str,
            min_cherries: int = 8, min_cols: int = 30, max_cols: int = 100):
    out_dir = Path(__file__).resolve().parent.parent / "results" / "exp2_pfam_sweep" / out_subdir
    cmd = [
        sys.executable, str(Path(__file__).resolve().parent / "exp2_pfam.py"),
        "--n-families", str(n_families),
        "--n-outer", str(n_outer),
        "--n-sgd-per-outer", "80",
        "--n-gibbs-per-outer", "1",
        "--lr", str(lr),
        "--l2", str(l2),
        "--init-pair-fraction", str(init_pair_fraction),
        "--init-H-scale", "0.3",
        "--min-cherries", str(min_cherries),
        "--min-cols", str(min_cols),
        "--max-cols", str(max_cols),
        "--seed", str(seed),
        "--out-dir", str(out_dir),
    ]
    print(f"\n=== {out_subdir}: l2={l2} n_families={n_families} ===")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    env["JAX_ENABLE_X64"] = "1"
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"FAILED ({res.returncode}):", res.stderr[-500:])
        return None
    print(res.stdout[-1500:])
    trace_path = out_dir / "trace.json"
    H_path = out_dir / "H_pooled.npy"
    if trace_path.exists() and H_path.exists():
        with open(trace_path) as f:
            trace = json.load(f)
        H = np.load(H_path)
        return dict(
            l2=l2, n_families=n_families,
            final_log_l=trace["log_l"][-1],
            final_H_norm=trace["H_norm"][-1],
            final_pairs=trace["n_pairs"][-1],
            elapsed=trace["elapsed_total"],
            top10_neg_idx=top10_neg_off_diag(H),
        )
    return None


def top10_neg_off_diag(H: np.ndarray) -> list[tuple[str, float]]:
    from tkfdp.lg08 import ALPHA_ORDER
    iu = np.triu_indices(20, k=1)
    off = H[iu]
    order = np.argsort(off)[:10]
    return [(f"{ALPHA_ORDER[iu[0][k]]}-{ALPHA_ORDER[iu[1][k]]}", float(off[k])) for k in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-outer", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.005)
    args = ap.parse_args()

    out_root = Path(__file__).resolve().parent.parent / "results" / "exp2_pfam_sweep"
    out_root.mkdir(parents=True, exist_ok=True)

    print("L2 sweep on 12 families (smaller corpus, easier to show selection bias):")
    l2_values = [0.05, 0.3, 1.0, 3.0]
    results = []
    for l2 in l2_values:
        r = run_one(n_families=12, l2=l2, n_outer=args.n_outer, lr=args.lr,
                    init_pair_fraction=0.4, seed=0,
                    out_subdir=f"l2_{l2:g}_n12")
        if r is not None:
            results.append(r)

    with open(out_root / "summary_l2_sweep.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n\n=== L2 sweep summary (n=12 families) ===")
    print(f"{'l2':>8s} {'log L':>11s} {'||H||_F':>9s} {'#pairs':>7s} {'elapsed':>8s}")
    for r in results:
        print(f"{r['l2']:8.3f} {r['final_log_l']:11.2f} {r['final_H_norm']:9.3f} {r['final_pairs']:7d} {r['elapsed']:8.1f}")
    print()
    print("Top-10 most-favored entries per L2:")
    for r in results:
        print(f"  l2={r['l2']:.2f}: " + ", ".join(f"{name}({v:+.2f})" for name, v in r['top10_neg_idx']))


if __name__ == "__main__":
    main()
