"""Build a deep Pfam-full corpus for one or more families.

Pipeline per family:
  1. Fetch Pfam-A.full alignment for the family from InterPro
     (gzipped Stockholm; cached in data/pfam_full/<fam>.full.gz).
  2. Encode case-insensitive (lowercase = uppercase, '.'/'-' = gap)
     to keep the user-requested raw-Stockholm-column convention; this
     keeps column indexing identical to the seed alignment's match-state
     coordinate system (modulo additional insert columns the seed
     dropped).
  3. Diverse subsample to N_target sequences via a greedy max-min
     identity sampler: pick a random seed, then iteratively add the
     sequence whose max-identity to the already-picked set is smallest.
  4. Write the subsample as a Stockholm file in
     data/pfam_full_processed/seed/<fam>.sto.
  5. Run FastTree-LG on the subsample, write
     data/pfam_full_processed/trees/<fam>.nwk.

Setting BIO_DATASETS_HOME to data/pfam_full_processed/ then makes
families_from_list work as if these were the "seed" alignments.

This is the minimum-viable Pfam-full corpus for our cherry pipeline.
For the full Marks-style DCA setup you'd want N=5000-50000 sequences
with cd-hit-style clustering at ~80% identity, but our cherries are
already a paired-leaf marginal so deep diversity at N=500-2000 is
sufficient and tractable in our compute budget.
"""

from __future__ import annotations

import argparse
import gzip
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from tkfdp.bio import AA_TO_IDX, GAP_INDEX

PFAM_FULL_RAW = Path(__file__).resolve().parent.parent / "data" / "pfam_full"
PFAM_FULL_RAW.mkdir(parents=True, exist_ok=True)


def fetch_pfam_full(family: str) -> Path:
    out = PFAM_FULL_RAW / f"{family}.full.gz"
    if out.exists() and out.stat().st_size > 1000:
        return out
    url = f"https://www.ebi.ac.uk/interpro/wwwapi/entry/pfam/{family}/?annotation=alignment:full"
    print(f"  fetching {url}")
    urllib.request.urlretrieve(url, out)
    return out


def parse_pfam_stockholm_gz(path: Path) -> dict[str, str]:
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


def encode_all_cols(seqs: dict[str, str]) -> tuple[list[str], np.ndarray]:
    """Encode keeping ALL Stockholm columns (no insert-state dropping).

    Conventions match `tkfdp.bio.encode_alignment`: case-insensitive
    A-Z -> AA index, '-' or '.' -> gap. The HMMer match/insert-state
    annotation is *not* used to drop columns — that's an HMM modeling
    convention, not a property of the underlying sequence data.

    The 'trimming' that Pfam already applies is the per-sequence
    domain-region coordinate range (encoded in the row name as
    UniProt/start-end); we don't add any further trimming.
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


def drop_gappy_rows(M: np.ndarray, names: list[str],
                     consensus_gap_threshold: float = 0.5,
                     insert_gap_threshold: float = 0.9,
                     min_consensus_coverage: float = 0.5,
                     max_insert_fraction: float = 0.2,
                     n_iters: int = 3
                     ) -> tuple[list[str], np.ndarray]:
    """Drop rows that have either (a) too few residues at consensus cols
    (lots of deletions) or (b) too many residues at insert-like cols
    (lots of family-rare insertions).

    Per outer iteration:
      col_gap_j = fraction of rows that are gap at column j
      consensus_col = col_gap < consensus_gap_threshold
      insert_col    = col_gap > insert_gap_threshold

      row is kept iff:
        # residues row has in consensus cols / # consensus cols
                                          >= min_consensus_coverage
        AND
        # residues row has in insert cols / # residues row has total
                                          <= max_insert_fraction

    Iterating the col-gap recomputation handles cascaded effects when
    dropping a clutch of insert-heavy rows makes more cols look like
    consensus; defaults to 3 sweeps.
    """
    keep_idx = np.arange(M.shape[0])
    for it in range(n_iters):
        Mc = M[keep_idx]
        if Mc.shape[0] == 0:
            break
        col_gap = (Mc == GAP_INDEX).mean(axis=0)
        consensus_col = col_gap < consensus_gap_threshold
        insert_col = col_gap > insert_gap_threshold
        n_consensus = int(consensus_col.sum())
        if n_consensus == 0:
            break

        is_residue = (Mc != GAP_INDEX)
        n_total_res = is_residue.sum(axis=1).clip(min=1)
        n_in_consensus = (is_residue & consensus_col[None, :]).sum(axis=1)
        n_in_insert = (is_residue & insert_col[None, :]).sum(axis=1)
        coverage = n_in_consensus / n_consensus
        insert_frac = n_in_insert / n_total_res

        keep_local = (coverage >= min_consensus_coverage) \
                     & (insert_frac <= max_insert_fraction)
        new_keep = keep_idx[keep_local]
        if len(new_keep) == len(keep_idx):
            break  # converged
        keep_idx = new_keep
    return ([names[i] for i in keep_idx], M[keep_idx])


def drop_all_gap_cols(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop columns that are all-gap after row dropping. Returns (M_kept,
    keep_col_mask) where the mask is over the original column indices.

    We keep this as the *only* col-dropping step the build does, and we
    do it AFTER row-dropping so the dropped columns are exactly the ones
    no surviving sequence has any residue at.
    """
    not_all_gap = (M != GAP_INDEX).any(axis=0)
    return M[:, not_all_gap], not_all_gap


def diverse_subsample_max_min(M: np.ndarray, names: list[str],
                                n_target: int,
                                rng: np.random.Generator) -> tuple[list[int], np.ndarray]:
    """Greedy max-min identity subsample. Picks a random seed, then iteratively
    adds the row whose max identity-to-picked is smallest.

    Cost: O(n_target * N * L). For N=130K, L=600, n_target=1000:
    1000 * 130000 * 600 = 7.8e10 ops via vectorized numpy. ~5-15 minutes.

    Returns (selected_idx, M_sub).
    """
    N, L = M.shape
    if N <= n_target:
        return list(range(N)), M

    # Caller is expected to have pre-dropped gap-heavy rows. We work on M directly.
    keep_idx = np.arange(N)

    # Precompute non-gap mask per row (for valid-pair counting in identity)
    rng_pick = int(rng.choice(len(keep_idx)))
    chosen = [keep_idx[rng_pick]]
    chosen_set = {chosen[0]}

    # Track max-identity-to-chosen per remaining row
    max_id = np.full(len(keep_idx), -1.0)
    # Identity to first chosen
    chosen_row = M[chosen[0]]
    nongap_chosen = chosen_row != GAP_INDEX

    def identity_to(target_row, target_nongap):
        # For all rows in keep_idx, compute identity = matches / valid positions
        rows = M[keep_idx]                              # (n_keep, L)
        valid = (rows != GAP_INDEX) & target_nongap[None, :]
        matches = (rows == target_row[None, :]) & valid
        n_valid = valid.sum(axis=1)
        n_match = matches.sum(axis=1)
        return n_match / np.maximum(n_valid, 1)

    max_id = identity_to(chosen_row, nongap_chosen)
    max_id[rng_pick] = 1.1   # mark as picked

    t0 = time.time()
    for step in range(1, n_target):
        # Pick the row with smallest max-identity (most diverse from picked set)
        argmin = int(np.argmin(max_id))
        if max_id[argmin] >= 1.0:
            break  # all already picked
        new_pick = keep_idx[argmin]
        chosen.append(new_pick); chosen_set.add(new_pick)
        # Update max-identity tracker with identity to the new pick
        new_row = M[new_pick]
        new_nongap = new_row != GAP_INDEX
        new_id = identity_to(new_row, new_nongap)
        max_id = np.maximum(max_id, new_id)
        max_id[argmin] = 1.1
        if step % 100 == 0:
            print(f"    picked {step+1}/{n_target}  (elapsed {time.time()-t0:.1f}s)")
    return chosen, M[chosen]


def write_stockholm(out_path: Path, names: list[str], M_sub: np.ndarray,
                     gf_lines: list[str] | None = None):
    """Write a minimal Stockholm file. We use uppercase amino-acid letters and
    '-' for gaps, no insert-state distinction. If `gf_lines` is supplied,
    those `#=GF` annotation lines are written verbatim (used to preserve
    SCOP/PDB cross-refs from the original seed)."""
    INV_AA = "ARNDCQEGHILKMFPSTWYV"
    with open(out_path, "w") as f:
        f.write("# STOCKHOLM 1.0\n")
        if gf_lines:
            for ln in gf_lines:
                f.write(ln if ln.endswith("\n") else ln + "\n")
        for name, row in zip(names, M_sub):
            seq = ''.join(INV_AA[c] if c < 20 else '-' for c in row)
            f.write(f"{name}  {seq}\n")
        f.write("//\n")


def read_seed_gf_dr_lines(family: str) -> list[str]:
    """Read #=GF DR cross-refs from the original ~/bio-datasets seed for
    `family`, so we can preserve them in the deep-corpus stockholm."""
    src = Path.home() / "bio-datasets" / "data" / "pfam" / "seed" / f"{family}.sto"
    if not src.exists():
        return []
    out = []
    with open(src) as f:
        for line in f:
            if line.startswith("#=GF DR") or line.startswith("#=GF AC"):
                out.append(line.rstrip("\n"))
    return out


def write_fasta_stripped(path: Path, names: list[str], M_sub: np.ndarray):
    """For FastTree input: write fasta with gaps removed (FastTree handles
    aligned input with '-' for gaps, but degapped works fine on conserved
    family alignments)."""
    INV_AA = "ARNDCQEGHILKMFPSTWYV"
    with open(path, "w") as f:
        for name, row in zip(names, M_sub):
            seq = ''.join(INV_AA[c] if c < 20 else '-' for c in row)
            f.write(f">{name}\n{seq}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", type=str, required=True,
                    help="Comma-separated list of Pfam IDs")
    ap.add_argument("--n-target", type=int, default=1000,
                    help="Diverse-subsample target size per family")
    ap.add_argument("--consensus-gap-threshold", type=float, default=0.5,
                    help="A column is consensus iff its gap fraction is below this.")
    ap.add_argument("--insert-gap-threshold", type=float, default=0.9,
                    help="A column is insert-like iff its gap fraction is above this.")
    ap.add_argument("--min-consensus-coverage", type=float, default=0.5,
                    help="Drop rows that cover less than this fraction of consensus cols "
                         "with residues (= rows with too many deletions in consensus).")
    ap.add_argument("--max-insert-fraction", type=float, default=0.2,
                    help="Drop rows where more than this fraction of residues fall in "
                         "insert-like cols (= rows with too many family-rare insertions). "
                         "Iterated 3x. After row drop, all-gap cols are dropped; the "
                         "surviving-col mask is preserved in the output stockholm "
                         "(#=GC kept_col_mask).")
    ap.add_argument("--out-root", type=Path,
                    default=Path(__file__).resolve().parent.parent
                            / "data" / "pfam_full_processed")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    seed_dir = args.out_root / "data" / "pfam" / "seed"
    tree_dir = args.out_root / "data" / "pfam" / "trees"
    fetch_dir = args.out_root / "fetch" / "pfam" / "splits"
    seed_dir.mkdir(parents=True, exist_ok=True)
    tree_dir.mkdir(parents=True, exist_ok=True)
    fetch_dir.mkdir(parents=True, exist_ok=True)

    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    rng = np.random.default_rng(args.seed)
    for fam in fams:
        print(f"\n=== {fam} ===")
        full_path = fetch_pfam_full(fam)
        seqs_all = parse_pfam_stockholm_gz(full_path)
        names, M = encode_all_cols(seqs_all)
        print(f"  loaded {M.shape[0]} sequences, L={M.shape[1]}")

        # Drop rows with too many deletions in consensus cols OR too many
        # residues at insert-like cols (i.e., insertions not seen in family).
        names, M = drop_gappy_rows(
            M, names,
            consensus_gap_threshold=args.consensus_gap_threshold,
            insert_gap_threshold=args.insert_gap_threshold,
            min_consensus_coverage=args.min_consensus_coverage,
            max_insert_fraction=args.max_insert_fraction,
        )
        print(f"  after deletion+insertion filter: {M.shape[0]} sequences")

        chosen, M_sub = diverse_subsample_max_min(M, names, args.n_target, rng)
        names_sub = [names[i] for i in chosen]
        print(f"  diverse subsample: {len(chosen)} sequences")

        # Drop all-gap columns after row-dropping
        M_sub, col_keep_mask = drop_all_gap_cols(M_sub)
        n_dropped = (~col_keep_mask).sum()
        if n_dropped > 0:
            print(f"  dropped {n_dropped} all-gap columns; final L={M_sub.shape[1]}")

        sto_path = seed_dir / f"{fam}.sto"
        gf_lines = read_seed_gf_dr_lines(fam)
        # Also encode the kept-col mask in a #=GC line so downstream code
        # can map original Stockholm cols -> surviving cols if needed.
        mask_str = ''.join('x' if k else '.' for k in col_keep_mask)
        gf_lines = list(gf_lines) + [f"#=GC kept_col_mask    {mask_str}"]
        write_stockholm(sto_path, names_sub, M_sub, gf_lines=gf_lines)
        print(f"  wrote {sto_path} ({len(gf_lines)} GF DR/AC lines preserved)")

        fasta_path = args.out_root / f"{fam}.fasta"
        write_fasta_stripped(fasta_path, names_sub, M_sub)
        nwk_path = tree_dir / f"{fam}.nwk"
        print(f"  running FastTree-LG ...")
        t0 = time.time()
        with open(fasta_path) as fin, open(nwk_path, "w") as fout:
            r = subprocess.run(["FastTree", "-lg", "-nosupport"],
                                stdin=fin, stdout=fout, stderr=subprocess.DEVNULL)
        if r.returncode != 0:
            print(f"  FastTree FAILED for {fam}; skipping tree")
            continue
        print(f"  tree at {nwk_path}  ({time.time()-t0:.1f}s)")

    # Write a synthetic 'split' file with all our families in 'train'.
    import json
    split = dict(version="pfam_full_synthetic", train=fams, val=[], test=[],
                  benchmark_families=[], counts={"train": len(fams), "val": 0, "test": 0},
                  seed=args.seed, ratios=[1.0, 0.0, 0.0],
                  n_families=len(fams), n_clans=0)
    with open(fetch_dir / "811-clan-resistant.json", "w") as f:
        json.dump(split, f, indent=2)
    print(f"\nWrote split with {len(fams)} train families.")
    print(f"To use: BIO_DATASETS_HOME={args.out_root} python ...")


if __name__ == "__main__":
    main()
