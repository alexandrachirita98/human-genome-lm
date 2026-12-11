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
#
# NOTE: do not reintroduce `zcat ... | head -c N | grep -q`. `head` closes the pipe,
#    `zcat` takes SIGPIPE and exits 141, and under `set -o pipefail` that fails the
#    whole pipeline even when grep matched. That is a false FATAL on a good file.
#    Here grep -m1 ends the stream itself, and only grep's status is consulted.
set +o pipefail
zcat "$OUT/hg38.fa.gz" | grep -m1 -q '[acgt]'
lowercase_found=${PIPESTATUS[1]}
set -o pipefail

if [ "$lowercase_found" -ne 0 ]; then
  echo "FATAL: no lowercase found: this is not the soft-masked hg38" >&2
  exit 1
fi
echo "OK: soft-masked hg38 downloaded, lowercase present"
