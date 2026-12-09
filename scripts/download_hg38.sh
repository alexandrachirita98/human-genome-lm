#!/bin/bash
# hg38, soft-masked. ~950 MB gzipped.
#
# IMPORTANT: THIS FILE IS SOFT-MASKED: repeats are LOWERCASE. That lowercase IS the
#    RepeatMasker annotation. Do not .upper() it. Ever. See stage 2.1.
set -euo pipefail
OUT="${1:-data/raw}"
mkdir -p "$OUT"

URL=https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz

echo "→ $URL"
curl -L --fail -C - -o "$OUT/hg38.fa.gz" "$URL"

# Sanity: the file must contain lowercase. If it doesn't, you got the wrong one.
if ! zcat "$OUT/hg38.fa.gz" | head -c 20000000 | grep -q '[acgt]'; then
  echo "FATAL: no lowercase in the first 20 MB: this is not the soft-masked hg38" >&2
  exit 1
fi
echo "OK: soft-masked hg38 downloaded, lowercase present"
