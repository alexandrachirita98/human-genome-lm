#!/bin/bash
# hg38, soft-masked. ~950 MB gzipped.
#
# Soft-masked: repeats are lowercase, and that lowercase is the only
# RepeatMasker annotation we get. Upper-casing the file discards it.
set -euo pipefail
OUT="${1:-data/raw}"
mkdir -p "$OUT"

URL=https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz

echo "→ $URL"
curl -L --fail -C - -o "$OUT/hg38.fa.gz" "$URL"

# The file must contain lowercase; without it this is the wrong download.
#
# Not `zcat ... | head -c N | grep -q`: `head` closes the pipe, `zcat` takes
# SIGPIPE and exits 141, and under `set -o pipefail` that fails the whole
# pipeline even when grep matched, reporting a good file as broken. grep -m1
# ends the stream itself, so only grep's status is consulted.
set +o pipefail
zcat "$OUT/hg38.fa.gz" | grep -m1 -q '[acgt]'
lowercase_found=${PIPESTATUS[1]}
set -o pipefail

if [ "$lowercase_found" -ne 0 ]; then
  echo "FATAL: no lowercase found: this is not the soft-masked hg38" >&2
  exit 1
fi
echo "OK: soft-masked hg38 downloaded, lowercase present"
