"""K-class extension of exp2_pfam.py.

Each column carries a class label c_s ∈ {0, ..., K-1}; the partition is
unchanged (size-2). H is a stack of K(K+1)/2 distinct (20, 20) Potts
slices, with H_{ab} = H_{ba} (same slice covers (a, b) and (b, a)).

Per-cherry pair contribution at column-pair (s, t):
    log P_{(x_a^s, x_a^t), (x_b^s, x_b^t)}(t_c; H_{c_s, c_t})
i.e., the joint generator is built from the slice indexed by the
unordered class pair {c_s, c_t}.

Singletons share the LG08 single-site rate (no class-specific profile
in this v0 minimal version — see implementation_notes.md Section 13a
"Optional extensions" for the upgrade path).

Outer alternation: SGD on `H_slices`, then joint Gibbs on (partner, class).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tkfdp.lg08 import ALPHA_ORDER, Q_LG08_J
from tkfdp.multiclass import (
    class_pair_idx_table,
    composite_log_likelihood_K,
    log_P_unique_K,
    n_class_pairs,
    project_slices_symmetric_zero_trace,
)
from tkfdp.partition_K import (
    FamilyKState,
    gibbs_sweep_K,
    init_from_pairs_K,
    init_random_K,
    n_pairs_K,
)
from tkfdp.pfam_data import FamilyCherries


@jax.jit
def log_P_LG08_jit(unique_t_):
    return jax.vmap(lambda t: jnp.log(jnp.clip(jsl.expm(Q_LG08_J * t), 1e-300, 1.0)))(unique_t_)


def build_corpus(families: list[FamilyCherries], tau_quantize: float = 0.01):
    """Pool cherries; quantize branch lengths to reduce log_P cache size.
    With FastTree's continuous branch lengths, every cherry can have a
    distinct tau, blowing the cache to L*K_pairs*A2*A2 floats. Rounding
    to ~0.01 cuts unique-t to ~200 with negligible likelihood error
    (cherry tau ~ 0.5-3 expected substitutions/site, so 0.01 step is
    ~0.5-2% relative)."""
    all_t = np.concatenate([fc.tau for fc in families])
    if tau_quantize > 0:
        all_t = np.round(all_t / tau_quantize) * tau_quantize
    unique_t, inv = np.unique(all_t, return_inverse=True)
    per_family = []
    cursor = 0
    for fc in families:
        C = fc.n_cherries
        tau_idx = inv[cursor: cursor + C].astype(np.int32)
        cursor += C
        per_family.append(dict(
            family=fc.family, L=fc.L, tau_idx=tau_idx,
            aa_a=fc.aa_a, aa_b=fc.aa_b, both_aa=fc.both_aa_mask(),
            n_cherries=C,
        ))
    return unique_t, per_family


def gather_pair_loglik_K(family_data: dict, log_P_K: np.ndarray,
                          cp_table: np.ndarray, cls: np.ndarray,
                          s: int) -> np.ndarray:
    """Returns array `pl[k_s, k_t, t]` of shape (K, K, L), giving
    cherry-summed log P_{(a^s, a^t), (b^s, b^t)}(t_c; H_{cp_table[k_s, k_t]}).

    For caller convenience we *materialise* over both k_s, k_t — the actual
    consumer indexes by the *current* c_t, so it never reads the off-diagonal
    of the third axis.
    """
    aa_a = family_data["aa_a"]; aa_b = family_data["aa_b"]
    both_aa = family_data["both_aa"]; tau_idx = family_data["tau_idx"]
    L = family_data["L"]; C = family_data["n_cherries"]
    K = cp_table.shape[0]
    a_s = aa_a[:, s].astype(np.int64)
    b_s = aa_b[:, s].astype(np.int64)
    valid_s = both_aa[:, s]

    aa_a_64 = aa_a.astype(np.int64); aa_b_64 = aa_b.astype(np.int64)
    start = a_s[:, None] * 20 + aa_a_64
    end = b_s[:, None] * 20 + aa_b_64

    out = np.zeros((K, K, L), dtype=np.float64)
    cp_idx_arr = cp_table[:, :, None]   # (K, K, 1) for broadcasting
    for c in range(C):
        if not valid_s[c]:
            continue
        v = both_aa[c, :]
        if not v.any():
            continue
        si = start[c, v]; ei = end[c, v]
        ti = tau_idx[c]
        # Vectorized gather: log_P_K[cp_table, ti, si, ei] -> (K, K, |v|)
        gather = log_P_K[cp_idx_arr, ti, si[None, None, :], ei[None, None, :]]
        v_idx = np.flatnonzero(v)
        out[:, :, v_idx] += gather
    return out


def precompute_singleton_loglik(family_data: dict, log_P_LG08: np.ndarray):
    aa_a = family_data["aa_a"]; aa_b = family_data["aa_b"]
    both_aa = family_data["both_aa"]; tau_idx = family_data["tau_idx"]
    L = family_data["L"]; C = family_data["n_cherries"]
    out = np.zeros(L, dtype=np.float64)
    for c in range(C):
        v = both_aa[c, :]
        if not v.any(): continue
        a = aa_a[c, v].astype(np.int64); b = aa_b[c, v].astype(np.int64)
        out[v] += log_P_LG08[tau_idx[c]][a, b]
    return out


def build_obs_K(per_family: list[dict], states: list[FamilyKState],
                 cp_table: np.ndarray) -> np.ndarray:
    """Flatten (cherry, pair-edge) observations across families into
    (M, 4) array: (t_idx, class_pair_idx, start, end)."""
    rows = []
    for fd, st in zip(per_family, states):
        for s in range(fd["L"]):
            t = int(st.partner[s])
            if t <= s: continue
            valid = fd["both_aa"][:, s] & fd["both_aa"][:, t]
            if not valid.any(): continue
            tau_idx_c = fd["tau_idx"][valid]
            a_s = fd["aa_a"][valid, s].astype(np.int64); a_t = fd["aa_a"][valid, t].astype(np.int64)
            b_s = fd["aa_b"][valid, s].astype(np.int64); b_t = fd["aa_b"][valid, t].astype(np.int64)
            cp = int(cp_table[st.cls[s], st.cls[t]])
            cp_arr = np.full(int(valid.sum()), cp, dtype=np.int64)
            start = a_s * 20 + a_t; end = b_s * 20 + b_t
            rows.append(np.column_stack([tau_idx_c, cp_arr, start, end]))
    if rows:
        return np.concatenate(rows, axis=0)
    return np.zeros((0, 4), dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", type=str, default=None,
                    help="Comma-separated list of explicit Pfam IDs")
    ap.add_argument("--n-families", type=int, default=10)
    ap.add_argument("--min-cherries", type=int, default=8)
    ap.add_argument("--min-cols", type=int, default=30)
    ap.add_argument("--max-cols", type=int, default=120)
    ap.add_argument("--min-aa-fraction", type=float, default=0.0,
                    help="Drop columns where < this fraction of cherries have both ends as residues. "
                         "0.0 = keep all Stockholm columns (recommended). >0 changes column indexing.")
    ap.add_argument("--K", type=int, default=2,
                    help="Number of site classes")
    ap.add_argument("--n-outer", type=int, default=30)
    ap.add_argument("--n-sgd-per-outer", type=int, default=100)
    ap.add_argument("--n-gibbs-per-outer", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--l2", type=float, default=0.02)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--init-H-scale", type=float, default=0.3)
    ap.add_argument("--init-pair-fraction", type=float, default=0.4)
    ap.add_argument("--dp-alpha", type=float, default=10.0,
                    help="Partition prior concentration α (CRP-like edge cost = -2 log α)")
    ap.add_argument("--alpha-c", type=float, default=1.0,
                    help="Initial class-assignment Dirichlet-Multinomial concentration")
    ap.add_argument("--learn-alpha-c", action="store_true",
                    help="MAP-update α_c each outer iter from class counts (Gamma prior). "
                         "Used by both --use-tsb (canonical) and the symmetric finite-K "
                         "stopgap (deprecated once TSB is robust).")
    ap.add_argument("--use-tsb", action="store_true",
                    help="Use truncated stick-breaking site-class DP (canonical, "
                         "main.tex §7.4) instead of the symmetric finite-K Dirichlet-"
                         "Multinomial. Updates global stick weights {β_k} ~ Beta posterior "
                         "from pooled class counts after each outer iter; α_c learnable.")
    ap.add_argument("--tsb-mode", type=str, default='sample', choices=['sample', 'map'],
                    help="TSB stick update: 'sample' (Gibbs, draws from Beta posterior) "
                         "or 'map' (CAVI mean).")
    ap.add_argument("--alpha-c-prior-a", type=float, default=2.0,
                    help="Gamma(a, b) prior shape on α_c (only with --learn-alpha-c)")
    ap.add_argument("--alpha-c-prior-b", type=float, default=1.0,
                    help="Gamma(a, b) prior rate  on α_c (only with --learn-alpha-c)")
    ap.add_argument("--seed-from-pdb", action="store_true",
                    help="Initialize partitions from PDB contacts (still resampled by Gibbs).")
    ap.add_argument("--anchor-families", type=str, default="",
                    help="Comma-separated subset of families whose partition should be "
                         "FIXED to PDB contacts during training (only class labels resample). "
                         "Implies --seed-from-pdb for those families.")
    ap.add_argument("--pdb-contact-threshold", type=float, default=8.0)
    ap.add_argument("--pdb-min-separation", type=int, default=4)
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path,
                    default=Path(__file__).resolve().parent.parent / "results" / "exp2_pfam_K")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    K = args.K
    K_pairs = n_class_pairs(K)
    cp_table = class_pair_idx_table(K)

    # Deprecation warning: the symmetric finite-K Dirichlet-Multinomial path
    # is a stopgap; truncated stick-breaking (--use-tsb) is the canonical
    # method per main.tex §7.4 / implementation_notes.md §13.
    if K > 1 and not args.use_tsb:
        import warnings
        warnings.warn(
            "Using the symmetric finite-K Dirichlet-Multinomial site-class prior "
            "(stale-code path). The canonical method is truncated stick-breaking; "
            "pass --use-tsb to enable it. See main.tex §7.4 / "
            "implementation_notes.md §13.",
            DeprecationWarning, stacklevel=2)

    keep_masks = None
    if args.families:
        family_ids = [f.strip() for f in args.families.split(",") if f.strip()]
        print(f"Loading {len(family_ids)} explicit Pfam families ...")
        from tkfdp.pfam_data import families_from_list
        families, keep_masks = families_from_list(
            family_ids, min_cherries=args.min_cherries,
            min_aa_fraction=args.min_aa_fraction, return_keep_masks=True,
        )
    else:
        from tkfdp.pfam_data import families_from_split
        print(f"Loading {args.n_families} Pfam families from split={args.split} ...")
        families = families_from_split(
            split_name=args.split, n_families=args.n_families,
            min_cherries=args.min_cherries, min_columns=args.min_cols,
            max_columns=args.max_cols, seed=args.seed,
            min_aa_fraction=args.min_aa_fraction,
        )
    print(f"  Loaded {len(families)} families:")
    for fc in families:
        print(f"    {fc.family}: {fc.L} cols, {fc.n_cherries} cherries")
    if not families:
        print("ERROR: empty corpus."); sys.exit(2)

    # Anchor set: families whose partition is FIXED to PDB during training
    anchor_set = set()
    if args.anchor_families:
        anchor_set = set(f.strip() for f in args.anchor_families.split(",") if f.strip())
        print(f"Anchor families (partition fixed to PDB): {sorted(anchor_set)}")
    is_anchor = [fc.family in anchor_set for fc in families]

    # Optional PDB seeding (auto-enabled by anchor_set membership)
    need_pdb = args.seed_from_pdb or bool(anchor_set)
    pdb_pairs_per_family: list[list[tuple[int, int]] | None] = [None] * len(families)
    if need_pdb:
        if keep_masks is None:
            print("ERROR: PDB seeding/anchoring requires --families.")
            sys.exit(2)
        from tkfdp.bio import PFAM_SEED_DIR, parse_stockholm
        from tkfdp.pdb_contacts import pdb_contacts_for_family
        print("Fetching PDB contacts ...")
        for k, fc in enumerate(families):
            seqs = parse_stockholm(PFAM_SEED_DIR / f"{fc.family}.sto")
            info = pdb_contacts_for_family(fc.family, seqs,
                                             distance_threshold=args.pdb_contact_threshold,
                                             min_separation=args.pdb_min_separation)
            mask = keep_masks[k]
            orig_to_filt = -np.ones(len(mask), dtype=np.int64)
            orig_to_filt[mask] = np.arange(mask.sum())
            remapped = []
            if info is not None:
                for (i_o, j_o) in info.contact_pairs:
                    if i_o < len(mask) and j_o < len(mask):
                        i_f = orig_to_filt[i_o]; j_f = orig_to_filt[j_o]
                        if i_f >= 0 and j_f >= 0:
                            remapped.append((int(i_f), int(j_f)))
            pdb_pairs_per_family[k] = remapped
            print(f"  {fc.family}: {len(remapped)} PDB pairs after filter")

    unique_t, per_family = build_corpus(families)
    print(f"  Unique cherry distances: {len(unique_t)}")

    log_P_LG08 = np.asarray(log_P_LG08_jit(jnp.asarray(unique_t)))
    single_loglik_per_family = [precompute_singleton_loglik(fd, log_P_LG08) for fd in per_family]

    rng = np.random.default_rng(args.seed)
    states: list[FamilyKState] = []
    for fam_idx, fd in enumerate(per_family):
        seed_this = (args.seed_from_pdb or is_anchor[fam_idx]) and pdb_pairs_per_family[fam_idx]
        if seed_this:
            states.append(init_from_pairs_K(fd["family"], fd["L"], K,
                                              pdb_pairs_per_family[fam_idx], rng))
        else:
            n_pairs_init = int(fd["L"] * args.init_pair_fraction / 2)
            states.append(init_random_K(fd["family"], fd["L"], K, n_pairs_init, rng))

    print(f"Initial pair counts: {[n_pairs_K(s) for s in states]}")
    print(f"K = {K}, K_pairs = {K_pairs} unique slices, init class-counts:")
    for s in states[:3]:
        print(f"  {s.family}: {np.bincount(s.cls, minlength=K).tolist()}")

    # Init H_slices: (K_pairs, A, A), random sym zero-trace
    H_init = rng.normal(scale=args.init_H_scale, size=(K_pairs, 20, 20))
    H_init = 0.5 * (H_init + np.swapaxes(H_init, -1, -2))
    diag = np.einsum('kii->k', H_init) / 20
    H_init = H_init - diag[:, None, None] * np.eye(20)
    H = jnp.asarray(H_init)

    import optax
    optimizer = optax.adam(learning_rate=args.lr)
    opt_state = optimizer.init(H)
    l2 = args.l2

    @jax.jit
    def neg_penalized_log_l(H_, t_, o_):
        ll = composite_log_likelihood_K(H_, t_, o_)
        # off-diag L2 per slice
        off = H_ - jnp.einsum('kii->k', H_)[:, None, None] * jnp.eye(20) / 20  # zero-mean diag adjustment is small
        return -ll + 0.5 * l2 * jnp.sum(off * off)

    grad_fn = jax.jit(jax.grad(neg_penalized_log_l))
    loss_fn = jax.jit(composite_log_likelihood_K)

    unique_t_j = jnp.asarray(unique_t)
    cp_table_np = np.asarray(cp_table)
    log_pair_offset = -2.0 * np.log(args.dp_alpha)

    log_l_history = []; H_norm_history = []; n_pairs_history = []; iter_times = []
    class_balance_history = []; alpha_c_history = []; tsb_weights_history = []
    alpha_c_current = float(args.alpha_c)
    # TSB state: stick proportions and derived weights
    if args.use_tsb:
        from tkfdp.tsb import (stick_to_weights, update_betas_from_counts,
                                  map_update_alpha_c_from_betas)
        # initialize sticks at uniform-ish weights
        beta_curr = np.full(K - 1, 0.5, dtype=np.float64)
        rho_curr = stick_to_weights(beta_curr)
        log_rho_curr = np.log(np.clip(rho_curr, 1e-30, 1.0))
        if K == 1:
            print("WARN: --use-tsb with K=1 is a no-op (no sticks to break). Ignoring.")
            args.use_tsb = False

    t0_total = time.time()
    for it in range(args.n_outer):
        t_start = time.time()

        obs = build_obs_K(per_family, states, cp_table_np)
        if obs.shape[0] == 0:
            ll_now = float('nan')
        else:
            obs_j = jnp.asarray(obs)
            for sgd_step in range(args.n_sgd_per_outer):
                g = grad_fn(H, unique_t_j, obs_j)
                updates, opt_state = optimizer.update(g, opt_state)
                H = optax.apply_updates(H, updates)
                H = project_slices_symmetric_zero_trace(H)
            ll_now = float(loss_fn(H, unique_t_j, obs_j))

        # Build log_P_K for Gibbs
        log_P_K = np.asarray(log_P_unique_K(H, unique_t_j))   # (K_pairs, n_t, 400, 400)

        # Gibbs sweeps
        n_pairs_total = 0
        all_class_counts = np.zeros(K, dtype=np.int64)
        for fam_idx, (fd, st, sll) in enumerate(zip(per_family, states, single_loglik_per_family)):
            def pair_fn(s):
                return gather_pair_loglik_K(fd, log_P_K, cp_table_np, st.cls, s)
            fix_part = is_anchor[fam_idx]
            for _ in range(args.n_gibbs_per_outer):
                gibbs_sweep_K(st, pair_fn, sll, rng,
                                temperature=args.temperature,
                                log_pair_prior_offset=log_pair_offset,
                                alpha_c=alpha_c_current,
                                fix_partition=fix_part,
                                class_log_weights=(log_rho_curr if args.use_tsb else None))
            n_pairs_total += n_pairs_K(st)
            all_class_counts += np.bincount(st.cls, minlength=K)

        # Class-prior hyperparameter updates
        if args.use_tsb:
            beta_curr = update_betas_from_counts(
                all_class_counts, alpha_c_current, rng=rng, mode=args.tsb_mode)
            rho_curr = stick_to_weights(beta_curr)
            log_rho_curr = np.log(np.clip(rho_curr, 1e-30, 1.0))
            if args.learn_alpha_c:
                alpha_c_current = map_update_alpha_c_from_betas(
                    beta_curr,
                    prior_a=args.alpha_c_prior_a, prior_b=args.alpha_c_prior_b,
                )
            tsb_weights_history.append(rho_curr.tolist())
        elif args.learn_alpha_c:
            from tkfdp.dp_alpha import map_update_alpha_c
            counts_per_msa = [np.bincount(st.cls, minlength=K) for st in states]
            alpha_c_current = map_update_alpha_c(
                counts_per_msa, K=K,
                prior_a=args.alpha_c_prior_a, prior_b=args.alpha_c_prior_b,
            )
        alpha_c_history.append(alpha_c_current)

        H_norm = float(jnp.linalg.norm(H))
        elapsed = time.time() - t_start
        log_l_history.append(ll_now); H_norm_history.append(H_norm)
        n_pairs_history.append(n_pairs_total); iter_times.append(elapsed)
        class_balance_history.append(all_class_counts.tolist())
        extra = ""
        if args.use_tsb:
            extra = f"  ρ={[round(r, 3) for r in rho_curr.tolist()]}"
        print(f"[outer {it+1:3d}/{args.n_outer}] log L={ll_now:11.2f}  "
              f"||H||_F={H_norm:.3f}  pairs={n_pairs_total}  "
              f"class_counts={all_class_counts.tolist()}  α_c={alpha_c_current:.3f}{extra}  "
              f"({elapsed:.1f}s)")

    elapsed_total = time.time() - t0_total
    H_np = np.asarray(H)
    print(f"\nTotal elapsed: {elapsed_total:.1f}s ({elapsed_total/args.n_outer:.1f}s / outer)")

    # Save artifacts
    np.save(args.out_dir / "H_slices.npy", H_np)
    np.save(args.out_dir / "cp_table.npy", cp_table)
    final_states = {st.family: dict(
        partner=st.partner.tolist(), cls=st.cls.tolist(), L=st.L, K=st.K)
        for st in states}
    with open(args.out_dir / "final_states.json", "w") as f:
        json.dump(final_states, f, indent=2)
    with open(args.out_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2, default=str)
    with open(args.out_dir / "trace.json", "w") as f:
        json.dump(dict(
            log_l=log_l_history, H_norm=H_norm_history,
            n_pairs=n_pairs_history, iter_times=iter_times,
            class_balance=class_balance_history,
            alpha_c=alpha_c_history,
            tsb_weights=tsb_weights_history,
            elapsed_total=elapsed_total,
            families=[fc.family for fc in families],
        ), f, indent=2)

    # Heatmaps for each unique slice
    fig, axes = plt.subplots(1, K_pairs, figsize=(4 * K_pairs, 4))
    if K_pairs == 1: axes = [axes]
    vmax = float(np.abs(H_np).max())
    chem_order = "ILMVAFW" + "STNQGHC" + "DERKP" + "Y"
    chem_perm = np.array([ALPHA_ORDER.index(c) for c in chem_order])
    for slice_idx in range(K_pairs):
        # decode (a, b) from slice_idx
        a, b = None, None
        for aa in range(K):
            for bb in range(aa, K):
                if cp_table[aa, bb] == slice_idx:
                    a, b = aa, bb; break
            if a is not None: break
        H_chem = H_np[slice_idx][chem_perm][:, chem_perm]
        im = axes[slice_idx].imshow(H_chem, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")
        axes[slice_idx].set_xticks(range(20)); axes[slice_idx].set_yticks(range(20))
        axes[slice_idx].set_xticklabels(list(chem_order), fontsize=7)
        axes[slice_idx].set_yticklabels(list(chem_order), fontsize=7)
        axes[slice_idx].set_title(f"H_{{{a}{b}}}  ‖·‖={np.linalg.norm(H_np[slice_idx]):.1f}", fontsize=10)
        plt.colorbar(im, ax=axes[slice_idx], fraction=0.046)
    plt.tight_layout(); plt.savefig(args.out_dir / "H_slices_heatmap.png", dpi=120); plt.close(fig)

    print(f"\nArtifacts in: {args.out_dir}")


if __name__ == "__main__":
    main()
