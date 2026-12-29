"""Sweep DP concentration α and #partition samples on the same 12-family corpus.

Goal: see if (a) jacking up α (favouring singletons) tames the
selection-feedback ||H||_F drift, and/or (b) multi-sample MC over
partitions per SGD step breaks the feedback loop.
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


def run(alpha: float, n_part: int, out_dir: Path, n_outer: int = 15,
        n_families: int = 12) -> dict | None:
    cmd = [
        sys.executable, str(Path(__file__).resolve().parent / "exp2_pfam.py"),
        "--n-families", str(n_families),
        "--n-outer", str(n_outer),
        "--n-sgd-per-outer", "80",
        "--n-gibbs-per-outer", "1",
        "--lr", "0.005", "--l2", "0.3",
        "--init-pair-fraction", "0.4", "--init-H-scale", "0.3",
        "--min-cherries", "8", "--min-cols", "30", "--max-cols", "100",
        "--dp-alpha", str(alpha),
        "--n-partition-samples", str(n_part),
        "--out-dir", str(out_dir),
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    env["JAX_ENABLE_X64"] = "1"
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"FAILED ({res.returncode}):", res.stderr[-500:])
        return None
    print(res.stdout[-1200:])
    trace_path = out_dir / "trace.json"
    H_path = out_dir / "H_pooled.npy"
    if trace_path.exists() and H_path.exists():
        with open(trace_path) as f:
            trace = json.load(f)
        H = np.load(H_path)
        from tkfdp.lg08 import ALPHA_ORDER
        iu = np.triu_indices(20, k=1)
        off = H[iu]
        order = np.argsort(off)[:8]
        top = [(f"{ALPHA_ORDER[iu[0][k]]}-{ALPHA_ORDER[iu[1][k]]}", float(off[k])) for k in order]
        return dict(
            alpha=alpha, n_partition_samples=n_part,
            final_log_l=trace["log_l"][-1],
            final_H_norm=trace["H_norm"][-1],
            final_pairs=trace["n_pairs"][-1],
            elapsed=trace["elapsed_total"],
            top8=top,
        )
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-outer", type=int, default=15)
    args = ap.parse_args()

    out_root = Path(__file__).resolve().parent.parent / "results" / "exp2_pfam_alpha_sweep"
    out_root.mkdir(parents=True, exist_ok=True)

    results = []
    cells = [
        (1.0, 1),
        (3.0, 1),
        (10.0, 1),
        (30.0, 1),
        (1.0, 4),
        (3.0, 4),
    ]
    for alpha, n_part in cells:
        sub = out_root / f"alpha_{alpha:g}_K_{n_part}"
        print(f"\n=== alpha={alpha} K_partitions={n_part} ===")
        r = run(alpha=alpha, n_part=n_part, out_dir=sub, n_outer=args.n_outer)
        if r is not None:
            results.append(r)

    with open(out_root / "summary.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n\n=== Sweep summary (n=12 families, l2=0.3, %d outer iters) ===" % args.n_outer)
    print(f"{'α':>6} {'K':>3} {'log L':>11} {'||H||_F':>9} {'pairs':>7} {'elapsed':>8}  top-8 favoured")
    for r in results:
        top = ", ".join(f"{n}({v:+.2f})" for n, v in r['top8'])
        print(f"{r['alpha']:>6.1f} {r['n_partition_samples']:>3d} {r['final_log_l']:>11.0f} {r['final_H_norm']:>9.2f} {r['final_pairs']:>7.0f} {r['elapsed']:>8.0f}  {top}")


if __name__ == "__main__":
    main()
