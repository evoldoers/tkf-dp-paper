"""mfDCA on Pfam-FULL alignments.

Downloads (or reuses) per-family full alignments from InterPro, sub-
samples to a manageable size, restricts to the same set of columns
the seed-based pipeline used, and runs the standard mfDCA recipe
(see exp2_dca_baseline.py).

We compare per-family precision-at-K to the seed result to see whether
more sequences help.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import urllib.request
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from tkfdp.bio import (AA_TO_IDX, GAP_INDEX, PFAM_SEED_DIR,
                        encode_alignment, parse_stockholm)
from tkfdp.pdb_contacts import pdb_contacts_for_family
from tkfdp.pfam_data import families_from_list

# Reuse the DCA primitives
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp2_dca_baseline import (
    A_PLUS_GAP, encode_msa_with_gaps, evaluate_against_pdb,
    mfdca_couplings, reweight,
)


PFAM_FULL_DIR = Path(__file__).resolve().parent.parent / "data" / "pfam_full"
PFAM_FULL_DIR.mkdir(parents=True, exist_ok=True)


def fetch_pfam_full(family: str) -> Path:
    out = PFAM_FULL_DIR / f"{family}.full.gz"
    if out.exists() and out.stat().st_size > 1000:
        return out
    url = f"https://www.ebi.ac.uk/interpro/wwwapi/entry/pfam/{family}/?annotation=alignment:full"
    print(f"  fetching {url}")
    urllib.request.urlretrieve(url, out)
    return out


def parse_pfam_full(path: Path) -> dict[str, str]:
    """Stream-parse a gzipped Pfam Stockholm full alignment, return name->seq."""
    seqs: dict[str, str] = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#") or line.startswith("//"):
                continue
            parts = line.split(None, 1)
            if len(parts) >= 2:
                name, seq = parts[0], parts[1].replace(" ", "")
                seqs[name] = seqs.get(name, "") + seq
    return seqs


def keep_match_cols(seqs: dict[str, str]) -> dict[str, str]:
    """Drop insert columns from a Pfam Stockholm alignment: a column is an
    insert iff every row's character is lowercase or '.'."""
    if not seqs:
        return seqs
    rows = list(seqs.values())
    L = len(rows[0])
    is_match = []
    for j in range(L):
        col_chars = [r[j] if j < len(r) else '.' for r in rows]
        # match column iff no lowercase and no '.'  (i.e., contains only A-Z + '-')
        if all((c.isupper() or c == '-') for c in col_chars):
            is_match.append(j)
    is_match = np.array(is_match, dtype=np.int64)
    return {name: ''.join(s[j] for j in is_match) for name, s in seqs.items()}


def encode_full_alignment(seqs: dict[str, str]):
    """Encode a Pfam Stockholm alignment in the same case-insensitive,
    '.'/'-'-as-gap convention used by `tkfdp.bio.encode_alignment` for
    seed alignments. All stockholm columns are kept (match + insert);
    the seed-derived `keep_mask` will downselect to the columns the
    training pipeline actually uses.
    """
    names = list(seqs.keys())
    if not names:
        return [], np.zeros((0, 0), dtype=np.int8)
    L = len(seqs[names[0]])
    M = np.full((len(names), L), GAP_INDEX, dtype=np.int8)
    GAP_CHARS = {"-", "."}
    for i, name in enumerate(names):
        s = seqs[name]
        if len(s) != L: continue
        for j, c in enumerate(s.upper()):
            if c in GAP_CHARS:
                M[i, j] = GAP_INDEX
            else:
                M[i, j] = AA_TO_IDX.get(c, GAP_INDEX)
    return names, M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=str, default="PF00027,PF01035,PF01302")
    ap.add_argument("--max-seqs", type=int, default=5000,
                    help="Random-subsample to this many seqs to keep DCA tractable")
    ap.add_argument("--theta", type=float, default=0.8)
    ap.add_argument("--lam", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path,
                    default=Path("results/exp2_dca_full"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    target_families = [t.strip() for t in args.targets.split(",")]
    rng = np.random.default_rng(args.seed)

    # Need keep_mask from the seed pipeline so columns match what we'd train on.
    targets_seed, masks = families_from_list(target_families, min_cherries=5,
                                                return_keep_masks=True)
    seed_lookup = {tf.family: (tf, mask) for tf, mask in zip(targets_seed, masks)}

    results = []
    for family in target_families:
        # DCA standard practice: use match cols only of the full alignment.
        # (Our model's pipeline keeps all stockholm cols because site indices
        # need to register across cherries — that constraint doesn't apply
        # to DCA, which works on the MSA frequency table directly.)
        full_path = fetch_pfam_full(family)
        full_seqs_all = parse_pfam_full(full_path)
        full_seqs_match = keep_match_cols(full_seqs_all)
        if not full_seqs_match:
            print(f"  {family}: empty full match-cols; skip"); continue
        L_match = len(next(iter(full_seqs_match.values())))
        names, M_full = encode_alignment(full_seqs_match)

        # PDB truth in match-col indexing
        info = pdb_contacts_for_family(family, full_seqs_match,
                                         distance_threshold=8.0, min_separation=4)
        truth = set()
        if info:
            for (i, j) in info.contact_pairs:
                if 0 <= i < L_match and 0 <= j < L_match:
                    truth.add((min(int(i), int(j)), max(int(i), int(j))))
        if not truth:
            print(f"  {family}: no truth set; skip"); continue
        print(f"\n=== {family}: L_match={L_match}, |truth|={len(truth)} ===")

        # Subsample
        N_full = M_full.shape[0]
        if N_full > args.max_seqs:
            idx = rng.choice(N_full, size=args.max_seqs, replace=False)
            M_full = M_full[idx]
            print(f"    subsampled {N_full} -> {args.max_seqs}")
        else:
            print(f"    kept all {N_full} sequences")

        # mfDCA on full match-col alignment
        w = reweight(M_full, theta=args.theta)
        Meff = w.sum()
        print(f"    Meff (θ={args.theta}, full) = {Meff:.1f}")
        score = mfdca_couplings(M_full, w, lam=args.lam)
        ev = evaluate_against_pdb(score, truth, L_match, min_sep=4)
        print(f"    DCA top-{ev['K']} precision = {ev['precision_at_K']:.2%}  "
                f"({ev['hits_at_K']}/{ev['K']})")

        results.append(dict(
            family=family, L=int(L_match), N=int(M_full.shape[0]), Meff=float(Meff),
            n_truth=int(len(truth)), K=int(ev['K']),
            hits_at_K=int(ev['hits_at_K']),
            precision_at_K=float(ev['precision_at_K']),
        ))

    print("\n=== mfDCA on Pfam-FULL summary ===")
    print(f"{'family':>10s}  {'L':>4s}  {'N':>6s}  {'Meff':>7s}  {'truth':>5s}  {'hits':>4s}  {'prec':>6s}")
    for r in results:
        print(f"{r['family']:>10s}  {r['L']:>4d}  {r['N']:>6d}  {r['Meff']:>7.1f}  "
                f"{r['n_truth']:>5d}  {r['hits_at_K']:>4d}  {r['precision_at_K']:>6.1%}")

    with open(args.out_dir / "dca_full.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
