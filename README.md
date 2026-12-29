# TKF-DP: experiments, analysis and results

The experiment drivers, the figure and table scripts, the fitted parameters and
the result files behind MBE paper 2 (exchangeable and coupled coevolutionary
substitution models) and MBE paper 3 (TKF-DP).

This repository is the reproduction material the papers' data-availability
statements point to. It is developed directly, not generated from a private
tree, and the result files the papers quote are committed here rather than
attached to a release, so every number is traceable in the tree.

## What is here

| | |
|---|---|
| `experiments/` | the training and evaluation drivers |
| `analysis/` | figure generation, diagnostics, the table scripts, and `analysis/tests/` |
| `results/` | the fitted parameters and the result files the papers quote |

## Running anything here

The library these scripts import is
[evoldoers/tkf-dp](https://github.com/evoldoers/tkf-dp), which in turn needs
[evoldoers/tkf-mixdom](https://github.com/evoldoers/tkf-mixdom). Install both,
editable, so they resolve to checkouts and pick up their current state:

```bash
git clone https://github.com/evoldoers/tkf-dp.git
pip install -e tkf-dp
```

That pulls `tkfmixdom` in as a declared dependency. 170 files here import
`tkfdp` and used to resolve it as a sibling through `src/`, so without the
install they fail.

Corpora are public and not bundled: Pfam, BAliBASE 3, and the trRosetta
training set of structures and alignments. Some scripts read intermediates
from a private S3 bucket, named by `TKF_S3_BUCKET`; those intermediates are
derived from the public corpora, and the scripts that build them are here.
Cloud orchestration configuration is not here.

## Larger artifacts

Checkpoints too big to commit have releases on the library repository:
[`results/K4-emwarm-top1000-2026-05-09`](https://github.com/evoldoers/tkf-dp/releases/tag/results/K4-emwarm-top1000-2026-05-09),
the K=4 EM-warmup checkpoint on Pfam top-1000 behind Figures 3 to 5 and the
inf-PHMM K=4 row of Table 1, and
[`results/paper2-coupling-rates-2026-08-04`](https://github.com/evoldoers/tkf-dp/releases/tag/results/paper2-coupling-rates-2026-08-04).

## Related

- [evoldoers/tkf-dp](https://github.com/evoldoers/tkf-dp) — the library and the
  typeset specification
- [evoldoers/tkf-mixdom](https://github.com/evoldoers/tkf-mixdom) and
  [evoldoers/tkf-mixdom-paper](https://github.com/evoldoers/tkf-mixdom-paper) —
  the companion library and its experiments
- [tkfdp.net](https://tkfdp.net/) — the papers and the typeset specifications

The manuscripts themselves are not here.

## License

MIT, as in the library. See [LICENSE](LICENSE).
