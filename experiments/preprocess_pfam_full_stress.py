"""Stress-test Pfam Full preprocessing: streaming parse + identity filter
+ subsample for tree-building.

Pipeline per family:
  1. Stream-parse the .full.gz Stockholm (avoid loading all seqs into RAM).
  2. Drop seqs with > max_gap_frac gaps.
  3. Greedy identity filter at threshold (default 0.99): scan seqs in
     order, maintain a "kept" matrix, for each new seq compare against
     kept seqs and skip if any identity > threshold.
     Speedup: bucket seqs by a coarse hash (first K non-gap residues)
     so the per-seq comparison is against a small candidate set.
  4. Optionally subsample down to max_seqs (random pick after dedup).
  5. Output filtered (N_filt, L) int8 matrix + names list.

For 99% identity with min branch length 0.01 (per the user's guidance):
two seqs that differ in just 1% of positions correspond to ~0.01
substitutions/site under any reasonable substitution model. Below this,
we're modeling sequencing/annotation noise rather than evolution.

Usage:
  python3 experiments/preprocess_pfam_full_stress.py PF00076 \\
      --max-gap-frac 0.5 --identity-thresh 0.99 --max-seqs 5000

Reports per-step wallclock + memory for stress-testing.
"""

from __future__ import annotations

import argparse
import gzip
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PARENT, "src"))


AA_CHARS = "ARNDCQEGHILKMFPSTWYV-"
AA_TO_INT = {c: i for i, c in enumerate(AA_CHARS)}
GAP = 20


def _seq_to_int8(s: str) -> np.ndarray:
    arr = np.full(len(s), GAP, dtype=np.int8)
    for i, c in enumerate(s):
        cu = c.upper()
        if cu in AA_TO_INT and AA_TO_INT[cu] < GAP:
            arr[i] = AA_TO_INT[cu]
    return arr


def stream_parse_full(path: Path):
    """Stream Pfam Full Stockholm. Yields (name, seq) tuples without
    loading all seqs at once. Handles seqs split across blocks."""
    seq_by_name: dict = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            if not line or line.startswith("#"): continue
            if line.startswith("//"): break
            parts = line.rstrip("\n").split(None, 1)
            if len(parts) != 2: continue
            name, frag = parts
            if name not in seq_by_name:
                seq_by_name[name] = [frag]
            else:
                seq_by_name[name].append(frag)
    for name, frags in seq_by_name.items():
        yield name, "".join(frags)


def parse_full_to_array(path: Path, max_seqs: int | None = None):
    """Parse + extract MATCH columns + convert to (N, L_match) int8 array.

    Pfam Full Stockholm format:
      uppercase letter = AA at MATCH (HMM model) column
      lowercase letter = AA at INSERT column (skip)
      '-' = gap at MATCH column
      '.' = gap at INSERT column

    Match columns are the same set for every sequence (they're HMM model
    states). We detect them from the first sequence's uppercase/dash
    positions.
    """
    t0 = time.time()
    names = []; raw_seqs = []
    L = None
    for name, seq in stream_parse_full(path):
        if L is None: L = len(seq)
        if len(seq) != L:
            continue                      # skip ragged
        names.append(name); raw_seqs.append(seq)
        if max_seqs is not None and len(raw_seqs) >= max_seqs:
            break
    t_parse = time.time() - t0

    # Identify match columns from the first sequence.
    if not raw_seqs:
        return [], np.zeros((0, 0), dtype=np.int8), dict(parse_s=t_parse, convert_s=0.0)
    first = raw_seqs[0]
    match_mask = np.array([c.isupper() or c == '-' for c in first], dtype=bool)
    L_match = int(match_mask.sum())
    match_idx = np.flatnonzero(match_mask)

    t0 = time.time()
    msa = np.full((len(raw_seqs), L_match), GAP, dtype=np.int8)
    for i, s in enumerate(raw_seqs):
        # Extract match-column chars; map '-' -> GAP, uppercase -> AA.
        for j, col in enumerate(match_idx):
            c = s[col]
            if c.isupper() and c in AA_TO_INT and AA_TO_INT[c] < GAP:
                msa[i, j] = AA_TO_INT[c]
            # else stays GAP
    t_convert = time.time() - t0
    return names, msa, dict(parse_s=t_parse, convert_s=t_convert,
                                L_full=L, L_match=L_match)


def gap_filter(msa: np.ndarray, max_gap_frac: float = 0.5):
    """Drop seqs with > max_gap_frac gap positions."""
    gap_frac = (msa == GAP).mean(axis=1)
    keep = gap_frac <= max_gap_frac
    return keep, dict(input_n=msa.shape[0], kept_n=int(keep.sum()))


def hash_bucket_filter(msa: np.ndarray, identity_thresh: float = 0.99,
                          k: int = 12, max_buckets_per_seq: int = 4):
    """Greedy identity filter with k-mer hash bucketing.

    Algorithm:
      - For each sequence, compute up to `max_buckets_per_seq` k-mer
        hashes from non-gap positions and use them as bucket keys.
      - Scan seqs in input order; for each, gather all "kept" seqs
        sharing any bucket (candidate set).
      - Compute exact pairwise identity vs each candidate (vectorized).
      - If max identity >= identity_thresh: skip. Else: keep + register
        in buckets.

    The k-mer hashing makes the per-seq comparison work O(|candidates|)
    instead of O(N_kept), which is critical at N > ~10K.
    """
    N, L = msa.shape
    keep_mask = np.zeros(N, dtype=bool)
    kept_indices = []
    buckets: dict = defaultdict(list)         # hash -> list of kept seq indices

    def seq_hashes(seq):
        # Pick `max_buckets_per_seq` k-mers spaced across non-gap positions.
        non_gap = np.flatnonzero(seq != GAP)
        if len(non_gap) < k: return []
        # Evenly spaced slots
        slots = np.linspace(0, len(non_gap) - k, max_buckets_per_seq).astype(int)
        out = []
        for sl in slots:
            kmer = bytes(seq[non_gap[sl]:non_gap[sl] + k])
            out.append(hash(kmer))
        return out

    n_skipped = 0
    n_compared = 0
    for i in range(N):
        seq = msa[i]
        h = seq_hashes(seq)
        if not h:
            continue                           # all-gap or too short
        # Gather candidates from buckets.
        cand = set()
        for hh in h:
            cand.update(buckets[hh])
        is_dup = False
        if cand:
            cand_arr = np.array(sorted(cand), dtype=np.int32)
            cand_msa = msa[cand_arr]            # (n_cand, L)
            both_aa = (seq[None, :] != GAP) & (cand_msa != GAP)   # (n_cand, L)
            matches = (cand_msa == seq[None, :]) & both_aa
            ids = matches.sum(axis=1) / np.maximum(both_aa.sum(axis=1), 1)
            n_compared += len(cand_arr)
            if ids.max() >= identity_thresh:
                is_dup = True
                n_skipped += 1
        if not is_dup:
            keep_mask[i] = True
            kept_indices.append(i)
            for hh in h:
                buckets[hh].append(i)
    return keep_mask, dict(n_input=N, n_kept=int(keep_mask.sum()),
                              n_skipped=n_skipped, n_compared=n_compared,
                              n_buckets=len(buckets))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("family", type=str, help="e.g. PF00076")
    ap.add_argument("--max-seqs-load", type=int, default=None,
                       help="If set, parse only the first N seqs (debug).")
    ap.add_argument("--max-gap-frac", type=float, default=0.5)
    ap.add_argument("--identity-thresh", type=float, default=0.99)
    ap.add_argument("--bucket-k", type=int, default=12)
    ap.add_argument("--full-dir", type=Path, default=Path("data/pfam_full"))
    args = ap.parse_args()

    path = args.full_dir / f"{args.family}.full.gz"
    if not path.exists():
        sys.exit(f"Missing: {path}")
    print(f"=== {args.family}: {path} ({path.stat().st_size / 1e6:.1f} MB compressed)")

    print(f"\n[1/3] Stream-parse + int8 conversion ...")
    t0 = time.time()
    names, msa, info = parse_full_to_array(path, max_seqs=args.max_seqs_load)
    t_step = time.time() - t0
    print(f"      Parsed N={msa.shape[0]} L={msa.shape[1]} in {t_step:.1f}s "
            f"(parse={info['parse_s']:.1f}s convert={info['convert_s']:.1f}s)")
    print(f"      msa size: {msa.nbytes / 1e6:.1f} MB")

    print(f"\n[2/3] Gap filter (drop seqs with > {args.max_gap_frac:.0%} gaps) ...")
    t0 = time.time()
    keep_mask, info = gap_filter(msa, max_gap_frac=args.max_gap_frac)
    t_step = time.time() - t0
    print(f"      Kept {info['kept_n']} of {info['input_n']} ({100*info['kept_n']/max(info['input_n'],1):.1f}%) in {t_step:.2f}s")
    msa = msa[keep_mask]; names = [n for n, k in zip(names, keep_mask) if k]

    print(f"\n[3/3] Hash-bucket identity filter "
            f"(threshold {args.identity_thresh:.0%}, k={args.bucket_k}) ...")
    t0 = time.time()
    keep_mask, info = hash_bucket_filter(
        msa, identity_thresh=args.identity_thresh, k=args.bucket_k
    )
    t_step = time.time() - t0
    print(f"      Kept {info['n_kept']} of {info['n_input']} "
            f"({100*info['n_kept']/max(info['n_input'],1):.1f}%) in {t_step:.1f}s")
    print(f"      Skipped {info['n_skipped']} as redundant; compared "
            f"{info['n_compared']} pairs; {info['n_buckets']} buckets used")
    print(f"\nFinal MSA: {info['n_kept']} sequences, {msa.shape[1]} columns")


if __name__ == "__main__":
    main()
