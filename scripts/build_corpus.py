#!/usr/bin/env python3
"""hg38 FASTA -> one uint8 memmap per chromosome, plus a JSON index.

IMPORTANT: Preserves soft-masking. Lowercase bases become tokens 6-9, which IS the
   repeat annotation. Never collapse them onto 0-3.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

# The one source of truth for the alphabet.
BASES_UPPER = "ACGT"
PAD, MASK = 10, 5
N_TOKEN = 4
VOCAB_SIZE = 11

# 256-entry byte -> token lookup. Everything not listed becomes N.
_LUT = np.full(256, N_TOKEN, dtype=np.uint8)
for i, b in enumerate(BASES_UPPER):
    _LUT[ord(b)] = i          # A C G T  -> 0 1 2 3
    _LUT[ord(b.lower())] = 6 + i   # a c g t  -> 6 7 8 9

# Only the real chromosomes. Scaffolds, alts and patches add noise, not signal.
WANTED = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]


def encode(seq: bytes) -> np.ndarray:
    """bytes of FASTA sequence -> uint8 tokens, case preserved."""
    return _LUT[np.frombuffer(seq, dtype=np.uint8)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", default="data/raw/hg38.fa.gz")
    ap.add_argument("--out", default="data/corpus")
    ap.add_argument("--limit-chroms", nargs="*", default=None,
                    help="e.g. --limit-chroms chr21 chr22  (for the smoketest)")
    args = ap.parse_args()

    wanted = set(args.limit_chroms or WANTED)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    index: dict[str, dict] = {}
    opener = gzip.open if args.fasta.endswith(".gz") else open

    chrom: str | None = None
    chunks: list[bytes] = []

    def flush() -> None:
        """Write the chromosome we just finished reading."""
        nonlocal chunks
        if chrom is None or chrom not in wanted:
            chunks = []
            return
        tokens = encode(b"".join(chunks))
        path = out / f"{chrom}.u8"
        tokens.tofile(path)

        # The stats that prove the artifact works.
        counts = np.bincount(tokens, minlength=VOCAB_SIZE)
        n = int(tokens.size)
        repeat = int(counts[6:10].sum())
        gc = int(counts[1] + counts[2] + counts[7] + counts[8])
        acgt = n - int(counts[N_TOKEN])
        index[chrom] = {
            "path": path.name,
            "length": n,
            "n_frac": round(float(counts[N_TOKEN]) / n, 6),
            "repeat_frac": round(repeat / n, 6),
            "gc_frac": round(gc / acgt, 6) if acgt else 0.0,
        }
        print(f"  {chrom:6s} {n:>12,}  N={index[chrom]['n_frac']:.3f} "
              f"repeat={index[chrom]['repeat_frac']:.3f} "
              f"GC={index[chrom]['gc_frac']:.3f}")
        chunks = []

    print(f"reading {args.fasta}")
    with opener(args.fasta, "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                flush()
                chrom = line[1:].split()[0].decode()
            elif chrom in wanted:
                chunks.append(line.strip())
    flush()

    (out / "index.json").write_text(json.dumps(
        {"vocab_size": VOCAB_SIZE, "mask_token": MASK, "pad_token": PAD,
         "chroms": index}, indent=2))

    total = sum(c["length"] for c in index.values())
    print(f"\nOK: {len(index)} chromosomes, {total:,} bases -> {out}")
    # Genome-wide repeat fraction should land near 0.50. Far off => wrong FASTA.
    rf = sum(c["repeat_frac"] * c["length"] for c in index.values()) / total
    print(f"  repeat fraction {rf:.3f}  (expect ~0.50 for soft-masked hg38)")
    if rf < 0.2:
        print("  WARNING: repeat fraction far too low: was the FASTA uppercased?")


if __name__ == "__main__":
    main()
