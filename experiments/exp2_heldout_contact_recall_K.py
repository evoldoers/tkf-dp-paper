"""K-aware held-out contact-recovery test.

For each held-out target MSA with a known PDB structure, run partition
Gibbs at a trained H_slices on raw Stockholm columns (no global column
filter) and report contact recall vs PDB truth.

Two modes per H:
  - 'random':   Gibbs starts from random partition + random class labels
  - 'labeled':  Gibbs starts with the PDB contact pairs as initial pairs
                (the "anchor MSA" idea — at val time we hand the model
                the structural pairs and see if it preserves them).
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

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np

from tkfdp.bio import PFAM_SEED_DIR, parse_stockholm
from tkfdp.lg08 import Q_LG08_J
from tkfdp.multiclass import (
    class_pair_idx_table, log_P_unique_K, n_class_pairs,
)
from tkfdp.partition_K import (
    FamilyKState, gibbs_sweep_K, init_from_pairs_K, init_random_K, n_pairs_K,
)
from tkfdp.pdb_contacts import pdb_contacts_for_family
from tkfdp.pfam_data import families_from_list


@jax.jit
def _log_P_LG08_jit(t_):
    return jax.vmap(lambda t: jnp.log(jnp.clip(jsl.expm(Q_LG08_J * t), 1e-300, 1.0)))(t_)


def _gather_pair_K(fd, log_P_K, cp_table, tau_idx, s):
    aa_a = fd["aa_a"]; aa_b = fd["aa_b"]; both_aa = fd["both_aa"]
    L = fd["L"]; C = fd["n_cherries"]
    K = cp_table.shape[0]
    a_s = aa_a[:, s].astype(np.int64); b_s = aa_b[:, s].astype(np.int64)
    valid_s = both_aa[:, s]
    aa_a_64 = aa_a.astype(np.int64); aa_b_64 = aa_b.astype(np.int64)
    start = a_s[:, None] * 20 + aa_a_64
    end = b_s[:, None] * 20 + aa_b_64
    out = np.zeros((K, K, L), dtype=np.float64)
    cp = cp_table[:, :, None]
    for c in range(C):
        if not valid_s[c]: continue
        v = both_aa[c, :]
        if not v.any(): continue
        si = start[c, v]; ei = end[c, v]
        ti = tau_idx[c]
        gather = log_P_K[cp, ti, si[None, None, :], ei[None, None, :]]
        v_idx = np.flatnonzero(v)
        out[:, :, v_idx] += gather
    return out


def _single_loglik(fd, log_P_LG08, tau_idx):
    aa_a = fd["aa_a"]; aa_b = fd["aa_b"]; both_aa = fd["both_aa"]
    L = fd["L"]; C = fd["n_cherries"]
    out = np.zeros(L, dtype=np.float64)
    for c in range(C):
        v = both_aa[c, :]
        if not v.any(): continue
        a = aa_a[c, v].astype(np.int64); b = aa_b[c, v].astype(np.int64)
        out[v] += log_P_LG08[tau_idx[c]][a, b]
    return out


def _to_K_slices(H: np.ndarray, K: int) -> np.ndarray:
    if H.ndim == 2:
        K_pairs = K * (K + 1) // 2
        return np.broadcast_to(H, (K_pairs, 20, 20)).copy()
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=str,
                    default="PF01817,PF01302,PF01388,PF01035,PF00366")
    ap.add_argument("--specs", type=str, nargs="+",
                    default=[
                        "K=1:results/exp2_K1_nofilter_pdb/H_slices.npy",
                        "K=2:results/exp2_K2_pdb/H_slices.npy",
                        "K=3:results/exp2_K3_pdb/H_slices.npy",
                    ])
    ap.add_argument("--n-burnin", type=int, default=80)
    ap.add_argument("--n-samples", type=int, default=80)
    ap.add_argument("--dp-alpha", type=float, default=10.0)
    ap.add_argument("--alpha-c", type=float, default=1.0)
    ap.add_argument("--init-pair-fraction", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--include-anchor", action="store_true",
                    help="Also run a 'labeled' variant where the partition is initialized "
                         "with the PDB contact pairs (anchor-MSA experiment).")
    ap.add_argument("--out-dir", type=Path,
                    default=Path("results/exp2_heldout_contact_recall_K"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    target_families = [t.strip() for t in args.targets.split(",")]
    print(f"Loading {len(target_families)} target families (no-filter) ...")
    targets, masks = families_from_list(target_families, min_cherries=5,
                                          min_aa_fraction=0.0,
                                          return_keep_masks=True)

    # PDB truth in raw Stockholm col indexing — keep_mask is identity (all True)
    pdb_truth = {}
    for tf, mask in zip(targets, masks):
        seqs = parse_stockholm(PFAM_SEED_DIR / f"{tf.family}.sto")
        info = pdb_contacts_for_family(tf.family, seqs,
                                         distance_threshold=8.0, min_separation=4)
        truth = set()
        if info:
            for (i, j) in info.contact_pairs:
                if 0 <= i < tf.L and 0 <= j < tf.L:
                    truth.add((min(int(i), int(j)), max(int(i), int(j))))
        pdb_truth[tf.family] = truth
        print(f"  {tf.family}: L={tf.L}, cherries={tf.n_cherries}, |truth|={len(truth)}")

    # Pool unique tau
    all_t = np.concatenate([tf.tau for tf in targets])
    unique_t, inv = np.unique(all_t, return_inverse=True)
    log_P_LG08 = np.asarray(_log_P_LG08_jit(jnp.asarray(unique_t)))
    log_pair_offset = -2.0 * np.log(args.dp_alpha)

    rng = np.random.default_rng(args.seed)
    results = []
    for spec in args.specs:
        K_str, path = spec.split(":", 1)
        K = int(K_str.lstrip("K="))
        if not Path(path).exists():
            print(f"WARN: {path} missing; skip"); continue
        H = np.load(path)
        H_slices = _to_K_slices(H, K)
        cp_table = class_pair_idx_table(K)
        log_P_K = np.asarray(log_P_unique_K(jnp.asarray(H_slices), jnp.asarray(unique_t)))
        norms = [float(np.linalg.norm(H_slices[k])) for k in range(H_slices.shape[0])]
        print(f"\n=== {spec}  K={K}  slice norms: {[f'{n:.1f}' for n in norms]} ===")

        modes = ['random'] + (['labeled'] if args.include_anchor else [])
        for mode in modes:
            print(f"  -- mode={mode} --")
            cursor = 0
            per_fam = []
            for tf, mask in zip(targets, masks):
                fd = dict(family=tf.family, L=tf.L, n_cherries=tf.n_cherries,
                          aa_a=tf.aa_a, aa_b=tf.aa_b, both_aa=tf.both_aa_mask())
                tau_idx = inv[cursor: cursor + tf.n_cherries].astype(np.int64)
                cursor += tf.n_cherries
                sll = _single_loglik(fd, log_P_LG08, tau_idx)

                if mode == 'random':
                    n_pairs_init = int(tf.L * args.init_pair_fraction / 2)
                    state = init_random_K(tf.family, tf.L, K, n_pairs_init, rng)
                    fix_part = False
                else:  # 'labeled' anchor: partition pinned to PDB, class still resampled
                    truth_pairs_list = sorted(pdb_truth[tf.family])
                    state = init_from_pairs_K(tf.family, tf.L, K, truth_pairs_list, rng)
                    fix_part = True

                def pair_fn(s):
                    return _gather_pair_K(fd, log_P_K, cp_table, tau_idx, s)

                hits_8 = []; hits_8_within1 = []
                pairs_seen = []
                for it in range(args.n_burnin + args.n_samples):
                    gibbs_sweep_K(state, pair_fn, sll, rng,
                                    temperature=1.0, log_pair_prior_offset=log_pair_offset,
                                    alpha_c=args.alpha_c,
                                    fix_partition=fix_part)
                    if it >= args.n_burnin:
                        cur_pairs = set()
                        for s in range(tf.L):
                            t = int(state.partner[s])
                            if 0 <= t and s < t:
                                cur_pairs.add((s, t))
                        truth = pdb_truth[tf.family]
                        if truth:
                            hit = len(cur_pairs & truth)
                            # within-1 hit: any (s,t) in cur_pairs is "near" (within 1 col) of any truth
                            within1 = sum(
                                1 for (a, b) in cur_pairs
                                if any(abs(a - ta) + abs(b - tb) <= 1 for (ta, tb) in truth)
                            )
                            hits_8.append(hit); hits_8_within1.append(within1)
                        pairs_seen.append(len(cur_pairs))

                truth = pdb_truth[tf.family]
                avg_hits = float(np.mean(hits_8)) if hits_8 else 0.0
                avg_hits_w1 = float(np.mean(hits_8_within1)) if hits_8_within1 else 0.0
                avg_pairs = float(np.mean(pairs_seen))
                recall = avg_hits / max(len(truth), 1)
                recall_w1 = avg_hits_w1 / max(len(truth), 1)
                precision = avg_hits / max(avg_pairs, 1)
                row = dict(family=tf.family, L=tf.L, mode=mode, K=K,
                            n_truth=len(truth), avg_pairs=avg_pairs,
                            avg_hits=avg_hits, recall=recall,
                            avg_hits_within1=avg_hits_w1, recall_within1=recall_w1,
                            precision=precision)
                per_fam.append(row)
                print(f"    {tf.family}: pairs≈{avg_pairs:.1f}, "
                        f"hits={avg_hits:.1f}/{len(truth)} (rec={recall:.1%}), "
                        f"within1={avg_hits_w1:.1f} (rec_w1={recall_w1:.1%})")

            agg_truth = sum(r['n_truth'] for r in per_fam)
            agg_hits = sum(r['avg_hits'] for r in per_fam)
            agg_hits_w1 = sum(r['avg_hits_within1'] for r in per_fam)
            print(f"    AGGREGATE: hits={agg_hits:.1f}/{agg_truth} ({agg_hits/max(agg_truth,1):.1%}), "
                    f"within1={agg_hits_w1:.1f}/{agg_truth} ({agg_hits_w1/max(agg_truth,1):.1%})")
            results.append(dict(spec=spec, K=K, mode=mode,
                                  agg_truth=agg_truth, agg_hits=agg_hits,
                                  agg_hits_within1=agg_hits_w1,
                                  per_family=per_fam))

    print("\n=== Held-out contact recall (no-filter, K-aware) summary ===")
    print(f"{'spec':>40s}  {'mode':>8s}  {'rec':>6s}  {'rec_w1':>7s}")
    for r in results:
        print(f"{r['spec']:>40s}  {r['mode']:>8s}  "
                f"{r['agg_hits']/max(r['agg_truth'],1):>6.1%}  "
                f"{r['agg_hits_within1']/max(r['agg_truth'],1):>7.1%}")

    with open(args.out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
