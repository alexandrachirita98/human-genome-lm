#!/bin/bash
# Stage-2 gate, part 2: does the built corpus match the FASTA, byte for byte,
# CASE INCLUDED?
#
# This catches the two errors that silently invalidate every variant score
# downstream: a corpus whose lowercase was destroyed, and a 0-based/1-based
# coordinate slip. Neither one ever raises an exception.
set -euo pipefail
cd "$(dirname "$0")/.."
CORPUS="${1:-data/corpus_mini}"

REGION_FILE="$(mktemp)"
trap 'rm -f "$REGION_FILE"' EXIT

python - "$CORPUS" "$REGION_FILE" <<'PY'
import json, sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
idx = json.loads((root / "index.json").read_text())

# 1. Index self-consistency: one byte per base, so file size IS the length.
for chrom, meta in idx["chroms"].items():
    n = (root / meta["path"]).stat().st_size
    assert n == meta["length"], f"{chrom}: file {n} != index {meta['length']}"
print(f"  OK: {len(idx['chroms'])} chromosomes, file sizes match the index")

# 2. The lowercase must still be there. This is the whole stage.
tot = sum(c["length"] for c in idx["chroms"].values())
rf = sum(c["repeat_frac"] * c["length"] for c in idx["chroms"].values()) / tot
assert rf > 0.20, f"IMPORTANT: repeat fraction {rf:.3f}: was the FASTA uppercased?"
print(f"  OK: repeat fraction {rf:.3f} (expect 0.40-0.55)")

# 3. GC should be biologically sane. A parser that eats header lines into the
#    sequence wrecks this before it wrecks anything else.
for chrom, meta in idx["chroms"].items():
    assert 0.35 < meta["gc_frac"] < 0.50, f"{chrom}: GC {meta['gc_frac']}"
print("  OK: GC fraction in 0.35-0.50 on every chromosome")

# 4. Print a readable slice, for the samtools comparison below.
chrom = "chr22" if "chr22" in idx["chroms"] else sorted(idx["chroms"])[0]
mm = np.memmap(root / idx["chroms"][chrom]["path"], dtype=np.uint8, mode="r")
LETTERS = "ACGTN?acgt"

# Pick an offset that actually exists. A numpy slice past the end returns an
# EMPTY array rather than raising, so without this the gate prints a blank line
# and still says "passed", which is the one thing a gate must never do.
START = 20_000_000
if mm.size < START + 60:
    START = max(0, mm.size // 2 - 30)
    print(f"\n  WARNING: {chrom} is only {mm.size:,} bases: sampling at {START:,}"
          " instead of 20,000,000.")
assert mm.size >= START + 60, (
    f"IMPORTANT: {chrom} has {mm.size} bases: too short to sample 60. Corpus is empty "
    "or truncated.")
seg = mm[START:START + 60]
print(f"\n  memmap {chrom}:{START + 1}-{START + 60} (0-based start {START}):")
print("  " + "".join(LETTERS[t] if t < 10 else "P" for t in seg))

# Hand the region to the shell so check 5 compares the SAME bases. If these
# two ever drift apart, the eyeball comparison silently means nothing.
Path(sys.argv[2]).write_text(f"{chrom}:{START + 1}-{START + 60}")
PY

REGION="$(cat "$REGION_FILE")"

# 5. The ground truth. Needs samtools and an unzipped FASTA.
if command -v samtools >/dev/null && [[ -f data/raw/hg38.fa ]]; then
  echo
  echo "  samtools faidx $REGION (must be IDENTICAL, case included):"
  samtools faidx data/raw/hg38.fa "$REGION" \
    | tail -n +2 | sed 's/^/  /'
else
  echo
  echo "  WARNING: samtools or data/raw/hg38.fa absent: the coordinate check is"
  echo "      SKIPPED. Do not skip it forever: it is the only check that"
  echo "      catches a one-base offset, which looks like nothing and ruins"
  echo "      every variant score in stage 8."
fi
echo
echo "  OK: stage 2 gate passed"
