#!/usr/bin/env python3
"""Phase-A gate: assertions that only the FULL corpus can make.

The mini corpus cannot check genome-wide totals, and genome-wide totals are
exactly where a half-finished corpus build hides: it leaves a valid index.json
describing fewer chromosomes than you think you have.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("data/corpus")
idx = json.loads((ROOT / "index.json").read_text())
chroms = idx["chroms"]

fail = 0
def check(name: str, cond: bool, detail: str) -> None:
    global fail
    print(f"  {'✓' if cond else '✗'} {name}: {detail}")
    if not cond:
        fail = 1

print("phase A gate: full corpus")

# 1. All 24 primary chromosomes, no scaffolds, no alts.
want = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}
check("chromosomes", set(chroms) == want,
      f"{len(chroms)} present, {sorted(want - set(chroms)) or 'none'} missing")

# 2. Total length. hg38 primary assembly is 3.088 Gbp; 1% tolerance.
total = sum(c["length"] for c in chroms.values())
check("total length", abs(total - 3.088e9) / 3.088e9 < 0.01,
      f"{total / 1e9:.3f} Gb (expect 3.088)")

# 3. Repeat and N fractions, measured on a sample of three chromosomes. One byte
#    per base means a stride-1000 read is a fair unbiased sample and costs ms.
for chrom in ("chr1", "chr17", "chr21"):
    mm = np.memmap(ROOT / f"{chrom}.u8", dtype=np.uint8, mode="r")
    s = np.asarray(mm[::1000])
    rep = float((s >= 6).mean())
    n_frac = float((s == 4).mean())
    check(f"{chrom} repeat frac", 0.40 <= rep <= 0.60, f"{rep:.3f} (expect ~0.50)")
    check(f"{chrom} N frac", n_frac <= 0.15, f"{n_frac:.3f}")

# 4. The train split must be constructible, which it is not on the mini corpus.
sys.path.insert(0, ".")
from dnalm.genome import Genome, GenomeConfig  # noqa: E402
g = Genome(GenomeConfig(corpus=str(ROOT), split="train", window=1024))
check("train split", len(g.chroms) == 22, f"{len(g.chroms)} chromosomes (expect 22)")

# 5. And a sampled batch must come back with weights that mean 1.0, on real
#    bigWigs rather than the fixtures the stage gates used.
t, w = g.sample(8, np.random.default_rng(0))
check("sample shapes", t.shape == (8, 1024) and w.shape == (8, 1024),
      f"tokens {t.shape}, weights {w.shape}")
check("weights mean 1.0", abs(float(w.mean()) - 1.0) < 0.05,
      f"{float(w.mean()):.4f}")

print("\n✓ phase A gate passed" if not fail else "\n✗ phase A gate FAILED")
sys.exit(fail)
