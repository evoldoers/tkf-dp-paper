"""Held-out contact-recovery test for trained H matrices.

Uses the two H matrices trained earlier on a 7-family PDB-able train
corpus (PDB-seeded vs random-init) and asks: when we run unsupervised
partition Gibbs at this H on a *held-out* MSA from val/test split with
known PDB structure, how well does the resulting partition cover the
true Cα<8Å contacts?

Targets are val/test families never seen during training:
  - PF01817 (chorismate mutase II, 1csm, val)        L=80, 19 contacts
  - PF01302 (CAP-Gly, 1lpl, test)                    L=65, 24 contacts
  - PF01388 (ARID DNA-binding, 1bmy, test)           L=88, 31 contacts
  - PF01035 (DNA MTase DNA-binding, 1sfe, test)      L=81, 30 contacts
  - PF00366 (Ribosomal protein S17, 1rip, test)      L=68, 25 contacts

For each (H, target) pair we run partition Gibbs MCMC starting from a
random pair init (NO PDB seed at val time, the H has no privileged info
about the target), report mean recall + precision across MCMC samples.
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

from tkfdp.bio import parse_stockholm, PFAM_SEED_DIR
from tkfdp.generator import (build_joint_Q, joint_stationary,
                              log_transition_matrices, symmetrize_eigh)
from tkfdp.lg08 import Q_LG08_J
from tkfdp.partition import gibbs_sweep, init_random_pairs
from tkfdp.pdb_contacts import pdb_contacts_for_family
from tkfdp.pfam_data import families_from_list


@jax.jit
def _log_P_unique_jit(H_, t_):
    Q = build_joint_Q(H_)
    pi_j = joint_stationary(H_)
    Lambda, U_sym, sqrt_pij = symmetrize_eigh(Q, pi_j)
    return log_transition_matrices(t_, Lambda, U_sym, sqrt_pij)


@jax.jit
def _log_P_LG08_jit(t_):
    return jax.vmap(lambda t: jnp.log(jnp.clip(jsl.expm(Q_LG08_J * t), 1e-300, 1.0)))(t_)


def _gather_pair_loglik(fc, log_P_unique, tau_idx, s):
    aa_a = fc.aa_a; aa_b = fc.aa_b
    both_aa = fc.both_aa_mask()
    L = fc.L; C = fc.n_cherries
    a_s = aa_a[:, s].astype(np.int64); b_s = aa_b[:, s].astype(np.int64)
    valid_s = both_aa[:, s]
    aa_a_64 = aa_a.astype(np.int64); aa_b_64 = aa_b.astype(np.int64)
    start = a_s[:, None] * 20 + aa_a_64
    end = b_s[:, None] * 20 + aa_b_64
    out = np.zeros((C, L), dtype=np.float64)
    for c in range(C):
        if not valid_s[c]:
            continue
        v = both_aa[c, :]
        if v.any():
            P = log_P_unique[tau_idx[c]]
            out[c, v] = P[start[c, v], end[c, v]]
    return out.sum(axis=0)


def _single_loglik(fc, log_P_LG08, tau_idx):
    aa_a = fc.aa_a; aa_b = fc.aa_b; both_aa = fc.both_aa_mask()
    L = fc.L; C = fc.n_cherries
    out = np.zeros(L, dtype=np.float64)
    for c in range(C):
        v = both_aa[c, :]
        if not v.any(): continue
        a = aa_a[c, v].astype(np.int64); b = aa_b[c, v].astype(np.int64)
        out[v] += log_P_LG08[tau_idx[c]][a, b]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=str,
                    default="PF01817,PF01302,PF01388,PF01035,PF00366")
    ap.add_argument("--h-files", type=str, nargs="+",
                    default=["results/exp2_seed_pdb/H_pooled.npy",
                             "results/exp2_seed_random/H_pooled.npy"])
    ap.add_argument("--n-burnin", type=int, default=80)
    ap.add_argument("--n-samples", type=int, default=80)
    ap.add_argument("--dp-alpha", type=float, default=10.0,
                    help="α for the Gibbs prior at val time. Larger=more singletons.")
    ap.add_argument("--init-pair-fraction", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path,
                    default=Path("results/exp2_heldout_contact_recall"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    target_families = [t.strip() for t in args.targets.split(",")]
    print(f"Loading {len(target_families)} target families ...")
    targets, masks = families_from_list(target_families, min_cherries=5,
                                          return_keep_masks=True)
    pdb_truth = {}    # family -> (set of (i,j) PDB pairs)
    pdb_truth_near = {}
    for tf, mask in zip(targets, masks):
        seqs = parse_stockholm(PFAM_SEED_DIR / f"{tf.family}.sto")
        info = pdb_contacts_for_family(tf.family, seqs, distance_threshold=8.0,
                                        min_separation=4)
        info10 = pdb_contacts_for_family(tf.family, seqs, distance_threshold=10.0,
                                          min_separation=4)
        orig_to_filt = -np.ones(len(mask), dtype=np.int64)
        orig_to_filt[mask] = np.arange(mask.sum())
        s8, s10 = set(), set()
        if info:
            for (i, j) in info.contact_pairs:
                if i < len(mask) and j < len(mask):
                    fi, fj = orig_to_filt[i], orig_to_filt[j]
                    if fi >= 0 and fj >= 0:
                        s8.add((min(int(fi), int(fj)), max(int(fi), int(fj))))
        if info10:
            for (i, j) in info10.contact_pairs:
                if i < len(mask) and j < len(mask):
                    fi, fj = orig_to_filt[i], orig_to_filt[j]
                    if fi >= 0 and fj >= 0:
                        s10.add((min(int(fi), int(fj)), max(int(fi), int(fj))))
        pdb_truth[tf.family] = s8
        pdb_truth_near[tf.family] = s10
        print(f"  {tf.family}: filt L={tf.L}, cherries={tf.n_cherries}, PDB(<8Å)={len(s8)}, PDB(<10Å)={len(s10)}")

    # Pool unique tau across targets
    all_t = np.concatenate([tf.tau for tf in targets])
    unique_t, inv = np.unique(all_t, return_inverse=True)
    log_P_LG08 = np.asarray(_log_P_LG08_jit(jnp.asarray(unique_t)))
    log_prior_offset = -2.0 * np.log(args.dp_alpha)

    rng = np.random.default_rng(args.seed)
    results = []
    for hf in args.h_files:
        print(f"\n=== H = {hf} ===")
        H = np.load(hf)
        print(f"  ‖H‖_F = {np.linalg.norm(H):.2f}")
        log_P_unique = np.asarray(_log_P_unique_jit(jnp.asarray(H), jnp.asarray(unique_t)))

        cursor = 0
        per_fam = []
        for tf, mask in zip(targets, masks):
            tau_idx = inv[cursor: cursor + tf.n_cherries].astype(np.int64)
            cursor += tf.n_cherries

            sll = _single_loglik(tf, log_P_LG08, tau_idx)
            n_pairs_init = int(tf.L * args.init_pair_fraction / 2)
            state = init_random_pairs(tf.family, tf.L, n_pairs_init, rng)

            def pair_fn(s):
                return _gather_pair_loglik(tf, log_P_unique, tau_idx, s)

            recalls_8 = []; precisions_8 = []
            recalls_10 = []; precisions_10 = []
            n_pairs_samples = []
            U = max(tf.L * (tf.L - 9) // 2, 1)
            for it in range(args.n_burnin + args.n_samples):
                gibbs_sweep(state, pair_fn, sll, rng,
                              temperature=1.0, log_pair_prior_offset=log_prior_offset)
                if it >= args.n_burnin:
                    cur_pairs = set()
                    for s in range(tf.L):
                        t = int(state.partner[s])
                        if 0 <= t and s < t:
                            cur_pairs.add((s, t))
                    n_pairs_samples.append(len(cur_pairs))
                    truth = pdb_truth[tf.family]
                    near = pdb_truth_near[tf.family]
                    if truth:
                        hit = len(cur_pairs & truth)
                        hit10 = len(cur_pairs & near)
                        recalls_8.append(hit / len(truth))
                        precisions_8.append(hit / max(len(cur_pairs), 1))
                        recalls_10.append(hit10 / len(near))
                        precisions_10.append(hit10 / max(len(cur_pairs), 1))
            avg_pairs = float(np.mean(n_pairs_samples))
            random_baseline = avg_pairs * len(pdb_truth[tf.family]) / U if pdb_truth[tf.family] else 0.0
            row = dict(
                family=tf.family, L=tf.L,
                pdb_truth_8=len(pdb_truth[tf.family]),
                pdb_truth_10=len(pdb_truth_near[tf.family]),
                avg_pair_count=avg_pairs,
                recall_8=float(np.mean(recalls_8)) if recalls_8 else float('nan'),
                precision_8=float(np.mean(precisions_8)) if precisions_8 else float('nan'),
                recall_10=float(np.mean(recalls_10)) if recalls_10 else float('nan'),
                precision_10=float(np.mean(precisions_10)) if precisions_10 else float('nan'),
                random_expected_hits=random_baseline,
            )
            per_fam.append(row)
            print(f"  {tf.family}: pairs≈{avg_pairs:.1f}, "
                  f"recall(<8Å)={row['recall_8']:.2%} (rand≈{random_baseline:.1f}/{avg_pairs:.0f}), "
                  f"precision(<8Å)={row['precision_8']:.2%}, "
                  f"recall(<10Å)={row['recall_10']:.2%}")

        # Aggregate (sum hits / sum truth) for an overall measure
        total_truth_8 = sum(r['pdb_truth_8'] for r in per_fam)
        total_hits_8 = sum(r['recall_8'] * r['pdb_truth_8'] for r in per_fam)
        agg_recall = total_hits_8 / max(total_truth_8, 1)
        print(f"  AGGREGATE recall(<8Å): {agg_recall:.2%}  (total truth={total_truth_8})")
        results.append(dict(h_file=hf, H_norm=float(np.linalg.norm(H)),
                              aggregate_recall_8=agg_recall, per_family=per_fam))

    with open(args.out_dir / "results.json", "w") as f:
        json.dump(dict(targets=target_families, results=results), f, indent=2)

    print("\n\n=== Held-out contact recall summary ===")
    print(f"{'H':>50s}  {'rec(<8Å)':>10s}  per-family recall")
    for r in results:
        per_fam_str = " ".join(f"{p['family']}:{p['recall_8']:.0%}" for p in r['per_family'])
        print(f"{r['h_file']:>50s}  {r['aggregate_recall_8']:>10.1%}  {per_fam_str}")


if __name__ == "__main__":
    main()
