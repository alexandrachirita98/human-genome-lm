#!/bin/bash
# hg38 100-way multiz MAF, per chromosome (Blanchette et al. 2004, Genome Res
# 14:708-715). Input for the msa-input arm, via scripts/build_msa.py.
#
# chr21 and chr22 are the small ones: build those first and prove the pipeline.
# The whole 100-way MAF is on the order of a terabyte uncompressed, and quota is
# the binding constraint on the cluster, not GPU time.
#
#   scripts/download_msa.sh data/msa chr21 chr22
set -euo pipefail
OUT="${1:-data/msa}"
shift || true
CHROMS=("${@:-chr21 chr22}")
[[ $# -eq 0 ]] && CHROMS=(chr21 chr22)
mkdir -p "$OUT"

BASE=https://hgdownload.soe.ucsc.edu/goldenPath/hg38/multiz100way/maf

# Check the directory listing before pulling gigabytes: UCSC reorganises
# goldenPath without notice and a 404 body saved as chr21.maf.gz only shows up
# as a gzip error an hour later.
curl -sS -L --fail -o /dev/null "$BASE/" || {
  echo "FATAL: $BASE/ is not reachable; check the live path at"
  echo "  https://hgdownload.soe.ucsc.edu/goldenPath/hg38/"
  exit 1
}

for c in "${CHROMS[@]}"; do
  echo "→ $BASE/$c.maf.gz"
  curl -L --fail -C - -o "$OUT/$c.maf.gz" "$BASE/$c.maf.gz"
  # A truncated transfer is a valid file that build_msa.py would read as a
  # short chromosome full of MISSING, so test the archive before trusting it.
  gzip -t "$OUT/$c.maf.gz"
done

df -h "$OUT" | tail -1
echo "OK: ${CHROMS[*]} downloaded. Next: scripts/build_msa.py --maf $OUT/<chrom>.maf.gz --chrom <chrom>"
