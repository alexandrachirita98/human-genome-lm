#!/bin/bash
# phyloP and phastCons, both 470-way. 10.7 GiB + 4.7 GiB.
#
# IMPORTANT: BOTH MUST BE 470-WAY. hg38 has no phyloP241way (the URL 404s), and
#    phastCons exists only at this depth. Mixing depths multiplies two scores
#    calibrated on different species sets and nothing ever errors.
#
# These are TRAINING INPUTS, not evaluation extras (stage 3.1). Someone
# else already did the 470-species comparison; we download the answer.
set -euo pipefail
OUT="${1:-data/raw}"
mkdir -p "$OUT"

BASE=https://hgdownload.soe.ucsc.edu/goldenPath/hg38

echo "→ $BASE/phyloP470way/hg38.phyloP470way.bw"
curl -L --fail -C - -o "$OUT/phyloP.bw" \
  "$BASE/phyloP470way/hg38.phyloP470way.bw"

echo "→ $BASE/phastCons470way/hg38.phastCons470way.bw"
curl -L --fail -C - -o "$OUT/phastCons.bw" \
  "$BASE/phastCons470way/hg38.phastCons470way.bw"

# Readback smoke test: a bigWig that downloaded but is unreadable, or that names
# its chromosomes `22` instead of `chr22`, shows up here and not in a training run.
OUT="$OUT" python - <<'PY'
import os
import pyBigWig

out = os.environ["OUT"]
for p in (os.path.join(out, "phyloP.bw"), os.path.join(out, "phastCons.bw")):
    bw = pyBigWig.open(p)
    print(f"{p}: {len(bw.chroms())} chroms, chr22 len={bw.chroms().get('chr22')}")
    print("   chr22:20000000-20000010 =", bw.values("chr22", 20_000_000, 20_000_010))
    bw.close()
PY

echo "OK: phyloP470way + phastCons470way downloaded and readable"
