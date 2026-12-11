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
    # Streaming state, so peak memory is one buffer and not one chromosome.
    # chr1 held as a list of 4.1M line-objects costs ~0.4 GB in Python object
    # overhead alone, then b"".join() copies 250 MB, then encode() allocates
    # another 250 MB, all three live at once. On a SHARED LOGIN NODE that is
    # what gets you SIGKILLed with no traceback. Encode and write per buffer
    # instead, and carry only the 11 counts across the chromosome.
    buf: list[bytes] = []
    buf_bp = 0
    counts = np.zeros(VOCAB_SIZE, dtype=np.int64)
    fout = None

    # Encode in ~8 MB blocks: big enough that the LUT stays vectorised, small
    # enough that peak stays flat regardless of chromosome length.
    BUF_BP = 8 << 20

    def drain() -> None:
        """Encode whatever is buffered and append it to the open file."""
        nonlocal buf, buf_bp
        if not buf:
            return
        tokens = encode(b"".join(buf))
        tokens.tofile(fout)
        counts[:] += np.bincount(tokens, minlength=VOCAB_SIZE)
        buf = []
        buf_bp = 0

    def finish() -> None:
        """Close the chromosome we just finished and record its stats."""
        nonlocal fout
        if fout is None:
            return
        drain()
        fout.close()
        fout = None

        n = int(counts.sum())
        repeat = int(counts[6:10].sum())
        gc = int(counts[1] + counts[2] + counts[7] + counts[8])
        acgt = n - int(counts[N_TOKEN])
        index[chrom] = {
            "path": f"{chrom}.u8",
            "length": n,
            "n_frac": round(float(counts[N_TOKEN]) / n, 6),
            "repeat_frac": round(repeat / n, 6),
            "gc_frac": round(gc / acgt, 6) if acgt else 0.0,
        }
        print(f"  {chrom:6s} {n:>12,}  N={index[chrom]['n_frac']:.3f} "
              f"repeat={index[chrom]['repeat_frac']:.3f} "
              f"GC={index[chrom]['gc_frac']:.3f}", flush=True)

    print(f"reading {args.fasta}", flush=True)
    with opener(args.fasta, "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                finish()
                chrom = line[1:].split()[0].decode()
                counts[:] = 0
                if chrom in wanted:
                    fout = open(out / f"{chrom}.u8", "wb")
            elif fout is not None:
                s = line.strip()
                buf.append(s)
                buf_bp += len(s)
                if buf_bp >= BUF_BP:
                    drain()
    finish()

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
