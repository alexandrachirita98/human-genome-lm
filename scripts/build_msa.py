#!/usr/bin/env python3
"""hg38 100-way MAF -> per-chromosome uint8 memmap, shape (species, length).

Encoding reuses the corpus alphabet so one LUT serves both:
    A C G T -> 0 1 2 3 ,  N/missing -> 4 ,  gap '-' -> 10 (reusing PAD)

A memmap, not a tensor: chr1 alone is 250 Mbp x 100 species = 25 GB. The sampler
reads 1024-column slices, so the page cache does the work and nothing is held
resident. Same contract as build_corpus.py, deliberately.

    python scripts/build_msa.py --maf data/msa/chr22.maf.gz --chrom chr22
    python scripts/build_msa.py --maf data/msa/chr21.maf.gz --chrom chr21 \
        --species data/msa/species.txt
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

GAP = 10
MISSING = 4
CODE = np.full(256, MISSING, dtype=np.uint8)
for i, b in enumerate(b"ACGT"):
    CODE[b] = i
    # Soft-masked repeats collapse onto the same base: the MSA track carries
    # identity, not repeat state, which the token memmap already has.
    CODE[b + 32] = i
CODE[ord("-")] = GAP


def species_from_maf(maf_path: Path, max_blocks: int = 200) -> list[str]:
    """Species names in first-seen order, from the head of the file.

    The reference must come out first: MsaTrack and the gates read row 0 as
    hg38, and the MAF writes the reference as the first s-line of every block.
    """
    seen: list[str] = []
    blocks = 0
    with gzip.open(maf_path, "rt") as fh:
        for line in fh:
            if line.startswith("a "):
                blocks += 1
                if blocks > max_blocks:
                    break
            elif line.startswith("s "):
                sp = line.split()[1].split(".")[0]
                if sp not in seen:
                    seen.append(sp)
    return seen


def build(maf_path: Path, length: int, species: list[str], out: Path) -> tuple:
    idx = {s: i for i, s in enumerate(species)}
    arr = np.memmap(out, mode="w+", dtype=np.uint8, shape=(len(species), length))
    # Unaligned regions must read MISSING, never A: a zero-filled array would
    # claim every species has an A everywhere the alignment does not reach.
    arr[:] = MISSING

    block: dict[str, str] = {}
    ref_start = ref_cols = None
    n_blocks = 0
    with gzip.open(maf_path, "rt") as fh:
        for line in fh:
            if line.startswith("a "):
                _flush(arr, idx, block, ref_start, ref_cols)
                block, ref_start, ref_cols = {}, None, None
                n_blocks += 1
                if n_blocks % 100_000 == 0:
                    print(f"  {n_blocks:,} blocks", flush=True)
            elif line.startswith("s "):
                _, src, start, _size, strand, _srcsize, text = line.split()
                sp = src.split(".")[0]
                if ref_start is None:            # first s-line is the reference
                    if strand != "+":
                        # hg38 is always the plus strand in a multiz MAF. A
                        # minus-strand reference block would need its
                        # coordinates mirrored, so refuse rather than misplace
                        # every column after it.
                        raise ValueError(f"reference block on {strand} strand "
                                         f"at {src}:{start}")
                    ref_start, ref_cols = int(start), text
                if sp in idx:
                    block[sp] = text
    _flush(arr, idx, block, ref_start, ref_cols)
    arr.flush()
    return arr.shape, n_blocks


def _flush(arr, idx, block, ref_start, ref_cols) -> None:
    """Project one alignment block onto reference coordinates.

    The reference row contains gaps, which are insertions in other species.
    Those columns have no hg38 coordinate, so they are dropped. Keep them and
    the track slides out of step with the token memmap by the number of upstream
    insertions, and every variant is then scored at the wrong column.
    """
    if not block or ref_cols is None:
        return
    ref = np.frombuffer(ref_cols.encode(), dtype=np.uint8)
    keep = ref != ord("-")
    n = int(keep.sum())
    lo = ref_start
    hi = min(ref_start + n, arr.shape[1])
    if hi <= lo:
        return
    # Clip rather than drop: a block running past the chromosome end still
    # carries valid columns before it, and dropping the whole block would leave
    # a silent MISSING hole at the end of every chromosome.
    width = hi - lo
    for sp, text in block.items():
        row = CODE[np.frombuffer(text.encode(), dtype=np.uint8)]
        arr[idx[sp], lo:hi] = row[keep][:width]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maf", required=True, type=Path)
    ap.add_argument("--chrom", required=True)
    ap.add_argument("--corpus", default="data/corpus",
                    help="chromosome lengths come from its index.json, so the "
                         "MSA track and the token memmap cannot disagree")
    ap.add_argument("--out", default="data/msa")
    ap.add_argument("--species", type=Path,
                    help="one species per line, reference first; "
                         "default: first-seen order in the MAF")
    args = ap.parse_args()

    corpus = json.loads((Path(args.corpus) / "index.json").read_text())
    if args.chrom not in corpus["chroms"]:
        raise SystemExit(f"{args.chrom} not in {args.corpus}/index.json")
    length = int(corpus["chroms"][args.chrom]["length"])

    species = (args.species.read_text().split() if args.species
               else species_from_maf(args.maf))
    print(f"{args.chrom}: {length:,} bp x {len(species)} species "
          f"({len(species) * length / 1e9:.1f} GB)", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shape, n_blocks = build(args.maf, length, species, out / f"{args.chrom}.u8")

    index_path = out / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    index[args.chrom] = {"file": f"{args.chrom}.u8", "length": length,
                         "n_species": len(species), "species": species}
    index_path.write_text(json.dumps(index, indent=2))
    print(f"OK: {shape} from {n_blocks:,} blocks -> {out}/{args.chrom}.u8")


if __name__ == "__main__":
    main()
