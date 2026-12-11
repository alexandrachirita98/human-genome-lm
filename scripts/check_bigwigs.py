#!/usr/bin/env python3
"""Prove the conservation bigWigs are COMPLETE, not merely openable.

🔴 A truncated bigWig opens fine and returns zeros. Zeros are a plausible
   conservation track, so this failure silently turns phase E's headline
   experiment into a clean-looking null result. Check the content, not the file.

Re-run this every time a download is interrupted.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pyBigWig

# One interval per chromosome we actually train on, chosen mid-arm so it is
# neither centromere nor telomere: both are legitimately data-free.
PROBES = [("chr1", 100_000_000), ("chr7", 50_000_000), ("chr17", 40_000_000),
          ("chr21", 30_000_000), ("chr22", 30_000_000)]

PROBE_BP = 10_000

# The non-zero floor is PER TRACK, because the two tracks are not shaped alike
# and one global constant makes a healthy file fail.
#
# phyloP is a continuous log-ratio: nearly every aligned position carries some
# value, so a mid-arm 10 kb window really is ~99% non-zero.
#
# phastCons is a probability that is EXACTLY 0.000 at its 25th, 50th AND 75th
# percentile: ~91% of the genome scores near zero (stage 3.1 measured this, and
# it is why the weight formula carries a `+ 0.1`). Mid-arm probes are gene-rich
# so they run richer than that, but 30-75% non-zero is the healthy range, not a
# symptom. Demanding >50% here fails a complete file depending on which
# interval you happen to probe.
MIN_FRAC_NONZERO = {"phyloP": 0.90, "phastCons": 0.05}

# What truncation actually looks like: a bigWig whose data section is cut off
# returns flat zeros (or all-NaN), not a distribution. So for the sparse track
# the real question is "is there graded signal here at all", which a run of
# identical values answers no matter how sparse the track legitimately is.
MIN_DISTINCT = 5

# The signed-phyloP probe: one 100 kb window that must contain both a
# fast-evolving and a conserved position.
SIGN_PROBE = ("chr21", 30_000_000, 30_100_000)


def check(path: str | Path, name: str) -> bool:
    """Read five mid-arm intervals and report mean, range, fraction non-zero."""
    bw = pyBigWig.open(str(path))
    chroms = bw.chroms()
    print(f"\n{name}: {len(chroms)} chromosomes, header says "
          f"{bw.header()['nBasesCovered'] / 1e9:.2f} Gb covered")

    ok = True
    for chrom, pos in PROBES:
        if chrom not in chroms:
            # Some bigWigs name chromosomes `1` rather than `chr1`. That reads
            # as zeros for a whole chromosome downstream, so name the cause
            # here instead of 15 GPU-hours later.
            bare = chrom.removeprefix("chr")
            if bare in chroms:
                print(f"  ✗ {chrom} missing, but {bare!r} is present: this file "
                      f"uses Ensembl-style names and conserve.py queries {chrom!r}")
            else:
                print(f"  ✗ {chrom} missing from the file entirely")
            ok = False
            continue
        raw = np.asarray(
            bw.values(chrom, pos, pos + PROBE_BP, numpy=True), dtype=np.float32)
        frac_nan = float(np.isnan(raw).mean())
        v = np.nan_to_num(raw)
        frac_nonzero = float((v != 0).mean())
        distinct = int(np.unique(v).size)
        print(f"  {chrom}:{pos:,}  mean {v.mean():+.3f}  "
              f"range [{v.min():+.2f}, {v.max():+.2f}]  "
              f"nonzero {frac_nonzero:.1%}  distinct {distinct}")

        floor = MIN_FRAC_NONZERO[name]
        if frac_nonzero < floor:
            print(f"    ✗ only {frac_nonzero:.1%} non-zero, {name} should be "
                  f">={floor:.0%} here (truncated?)")
            ok = False
        elif distinct < MIN_DISTINCT:
            # Sparse is fine, flat is not: a cut-off data section returns one
            # repeated value, which no real conservation interval does.
            print(f"    ✗ only {distinct} distinct values in {PROBE_BP:,} bp: "
                  f"flat, not sparse (truncated?)")
            ok = False
        if frac_nan > 0.5:
            print(f"    ✗ {frac_nan:.1%} of this interval is unscored (NaN)")
            ok = False
    bw.close()
    return ok


def check_signed(path: str | Path) -> bool:
    """phyloP is a signed log-ratio: it MUST go negative somewhere.

    An all-positive track means you have phastCons under a phyloP filename,
    which is a real mix-up and it is silent.
    """
    chrom, start, end = SIGN_PROBE
    bw = pyBigWig.open(str(path))
    v = np.nan_to_num(np.asarray(
        bw.values(chrom, start, end, numpy=True), dtype=np.float32))
    bw.close()
    signed = bool((v < -0.5).any() and (v > 0.5).any())
    print(f"\nphyloP spans negative to positive: {signed}")
    if not signed:
        print("  ✗ phyloP must be signed. An all-positive track is phastCons.")
    return signed


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=Path("data/raw"),
                   help="directory holding phyloP.bw and phastCons.bw")
    p.add_argument("--phylop", type=Path, default=None)
    p.add_argument("--phastcons", type=Path, default=None)
    args = p.parse_args()

    phylop = args.phylop or args.raw / "phyloP.bw"
    phastcons = args.phastcons or args.raw / "phastCons.bw"

    missing = [str(f) for f in (phylop, phastcons) if not f.exists()]
    if missing:
        print("✗ missing: " + ", ".join(missing))
        print("  run scripts/download_conservation.sh first")
        return 1

    a = check(phylop, "phyloP")
    b = check(phastcons, "phastCons")
    signed = check_signed(phylop)

    print()
    if a and b and signed:
        print("✓ both bigWigs look complete")
        return 0
    print("✗ bigWig check FAILED, re-download before training anything")
    return 1


if __name__ == "__main__":
    sys.exit(main())
