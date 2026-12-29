"""Synthetic validation of the Potts DP CRP-Gibbs (item 6).

Sets up K_c = 4 site classes, K_H = 2 ground-truth Potts atoms
(charge-complementary-like vs hydrophobic-like). Class-pairs (c, c')
are assigned to one of the two atoms by the rule
  h_true(c, c') = (c + c') % 2.
We then define a synthetic log-pair-likelihood scorer that prefers
each class-pair's true atom (by penalising L2 distance from the
target). Run the CRP-Gibbs sweep over all class-pairs and verify:
  1. K_H_active converges to 2 (matching the truth).
  2. The grouping (modulo label permutation) matches.
  3. alpha_H is updated sensibly via Escobar-West.

This test exercises only the Potts DP module in isolation — no Pfam
data, no per-class profiles, no per-site etas. The new-atom marginal
is supplied as a callable that returns a hand-crafted (log_marg, H_hat)
pair so we can drive the test without invoking the full Laplace
mixture (which is exercised in its own validation file).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from tkfdp.potts_dp import (PottsDPState, _class_pair_idx,
                              alpha_H_map_update,
                              escobar_west_alpha_H_update,
                              gibbs_step_assignment, init_potts_dp)


def co_clustering_accuracy(h_pred: np.ndarray, h_true: np.ndarray) -> float:
    """Fraction of pair-of-pairs whose co-clustering matches the truth."""
    n = len(h_pred)
    n_match = 0; n_total = 0
    for i in range(n):
        for j in range(i + 1, n):
            same_pred = (h_pred[i] == h_pred[j])
            same_true = (h_true[i] == h_true[j])
            if same_pred == same_true:
                n_match += 1
            n_total += 1
    return n_match / max(n_total, 1)


def main():
    K_c = 4
    A = 20
    rng = np.random.default_rng(0)
    cp_table, pairs = _class_pair_idx(K_c)
    n_pairs = len(pairs)

    # Ground truth: 2 atoms, each random symmetric A x A.
    def random_atom(seed):
        r = np.random.default_rng(seed)
        H = r.normal(scale=0.5, size=(A, A))
        H = 0.5 * (H + H.T)
        np.fill_diagonal(H, 0.0)
        return H
    atoms_true = np.stack([random_atom(11), random_atom(22)])
    h_true = np.array([(c + cp) % 2 for (c, cp) in pairs])

    # Synthetic scorer: -3 * ||target - atom||^2 (strong signal).
    def make_log_pair_lik_fn(c, cp):
        target = atoms_true[h_true[cp_table[c, cp]]]
        return lambda atom: -3.0 * float(np.sum((target - atom) ** 2))

    # New-atom marginal: returns (log_marg, H_hat). For this test, set the
    # new-atom marginal to a moderate value (well below the score of an
    # existing-correct-atom, but well above the score of an existing-wrong-
    # atom). H_hat is the true target so the new-atom branch creates the
    # right atom when it wins. The exact log_marg matters: too high and
    # we'd over-create atoms even when an existing atom matches; too low
    # and we'd never create atoms when needed.
    # Score of existing-correct-atom: 0 (target distance 0).
    # Score of existing-wrong-atom (random): roughly -3 * 2 * 210 * 0.5^2 = -315.
    # log_marg in between gives clean preference for matching existing.
    def make_new_atom_marginal_fn(c, cp):
        target = atoms_true[h_true[cp_table[c, cp]]]
        def fn():
            return -10.0, target
        return fn

    # Initialize: collapse all class-pairs to a single (random) atom.
    mu_prior = np.zeros((A, A)); tau_prior = np.full((A, A), 4.0)
    state = init_potts_dp(K_c=K_c, alpha_H=1.0, mu_prior=mu_prior,
                            tau_prior=tau_prior, rng=rng,
                            strategy='one_atom')

    print(f"Ground truth: K_H=2,  pairs[0..{n_pairs-1}] -> h_true={h_true.tolist()}")
    print(f"Init: K_H_active={len(state.atoms)}, counts={state.counts.tolist()}, "
          f"alpha_H={state.alpha_H:.3f}")
    print()

    for sweep in range(15):
        perm = rng.permutation(n_pairs)
        for k in perm:
            c, cp = pairs[k]
            log_pair_lik = make_log_pair_lik_fn(c, cp)
            new_atom_marg = make_new_atom_marginal_fn(c, cp)
            state = gibbs_step_assignment(state, c, cp, log_pair_lik,
                                            new_atom_marg, rng)
        # Use the actual Escobar-West Gibbs sampler this time.
        new_alpha = escobar_west_alpha_H_update(
            len(state.atoms), n_pairs, state.alpha_H, rng=rng)
        state = PottsDPState(K_c=state.K_c, A=state.A, atoms=state.atoms,
                                assignments=state.assignments,
                                counts=state.counts, alpha_H=new_alpha,
                                mu_prior=state.mu_prior,
                                tau_prior=state.tau_prior)
        h_recovered = np.array([state.assignments[c, cp] for (c, cp) in pairs])
        acc = co_clustering_accuracy(h_recovered, h_true)
        print(f"sweep {sweep+1:2d}: K_H={len(state.atoms)}  "
                f"counts={state.counts.tolist()}  "
                f"alpha_H={state.alpha_H:.3f}  "
                f"co-clust acc={acc:.2%}")

    # Final report
    print()
    h_recovered = np.array([state.assignments[c, cp] for (c, cp) in pairs])
    print(f"Pairs (c, c') and their assignments (recovered vs true):")
    for k, (c, cp) in enumerate(pairs):
        marker = "*" if (h_recovered[k] != h_true[k]) and (
            (h_recovered == h_recovered[k]).sum() != (h_true == h_true[k]).sum()
        ) else ""
        print(f"  ({c}, {cp}) -> recovered atom {h_recovered[k]} | true atom {h_true[k]}  {marker}")

    final_acc = co_clustering_accuracy(h_recovered, h_true)
    print(f"\nFinal co-clustering accuracy: {final_acc:.2%}")
    print(f"K_H_active converged to {len(state.atoms)} (target = 2).")


if __name__ == "__main__":
    main()
