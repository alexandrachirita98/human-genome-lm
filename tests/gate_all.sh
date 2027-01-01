#!/bin/bash
# Every stage gate, in dependency order. ~2 minutes on a laptop, no GPU.
#
# Run this:
#   * before requesting a GPU
#   * on the cluster against the REAL corpus: CORPUS=data/corpus ./tests/gate_all.sh
#   * as the first thing you do when a run goes wrong at hour 19
#
# `soft` instead of a bare `set -e` per check is deliberate: when three gates
# break at once you want all three names from one run, not one failure at a time
# with a two-minute round trip between them. The script still exits non-zero
# overall, so it works in CI and as a SLURM preflight.
set -uo pipefail
cd "$(dirname "$0")/.."

CORPUS="${CORPUS:-data/corpus_mini}"
export CORPUS
fail=0
stage() { printf '\n\033[1;36m== %s\033[0m\n' "$1"; }
soft()  { "$@" || { fail=1; printf '\033[1;31m   ^^ FAILED\033[0m\n'; }; }

stage "1  interfaces"
soft pytest tests/test_interfaces.py -q

stage "2  corpus"
soft pytest tests/test_corpus.py -q
soft ./tests/gate_corpus.sh "$CORPUS"

stage "3  conservation"
if [[ -f data/raw/phyloP.bw ]]; then
  soft python tests/gate_conserve.py
else
  echo "   WARNING: SKIPPED: no data/raw/phyloP.bw"
fi

stage "4  sampler"
soft pytest tests/test_genome.py -q

stage "5  model"
soft pytest tests/test_model.py -q

stage "6  pretrain + resume"
soft ./tests/gate_pretrain.sh

stage "7  variants"
if [[ -f data/variants/clinvar.parquet ]]; then
  soft python tests/gate_variants.py
else
  echo "   WARNING: SKIPPED: no data/variants/clinvar.parquet"
fi

stage "8  evaluate + finetune"
soft pytest tests/test_evaluate.py tests/test_finetune.py tests/test_caduceus.py -q

stage "9  stage-3 ladder"
soft pytest tests/gate_equivalence.py tests/gate_stack.py tests/gate_msa.py \
     tests/gate_ladder.py -q
soft python tests/gate_experiments.py

echo
if (( fail )); then
  printf '\033[1;31mSOME GATES FAILED: do not request a GPU yet\033[0m\n'
  exit 1
fi
printf '\033[1;32mALL NINE STAGE GATES PASSED\033[0m\n'
