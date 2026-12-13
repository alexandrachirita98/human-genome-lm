#!/bin/bash
# One entry point for every stage. The SLURM scripts call this, so a cluster run
# and a laptop run are the same command.
#
#   ./run.sh corpus                 build the memmap corpus from hg38
#   ./run.sh conserved-index        build the conserved-window index
#   ./run.sh variants               build the ClinVar table
#   ./run.sh gates                  every stage gate, in dependency order
#   ./run.sh pretrain [args...]     stage-1 pre-training
#   ./run.sh zeroshot CKPT|ENCODER  zero-shot LLR: a .pt file, or caduceus, ntv2=HF_ID, ...
#   ./run.sh finetune ARM [args]    stage-2 fine-tuning
#   ./run.sh backup push|status|restore  workstation checkpoint copies
set -euo pipefail
cd "$(dirname "$0")"

[[ -n "${VIRTUAL_ENV:-}" || -n "${CONDA_PREFIX:-}" ]] || \
  echo "WARNING: no venv active: did you 'source .venv/bin/activate'?" >&2

cmd="${1:?usage: ./run.sh <corpus|conserved-index|variants|gates|pretrain|zeroshot|finetune|backup>}"
shift || true

case "$cmd" in
  corpus)           python scripts/build_corpus.py "$@" ;;
  conserved-index)  python -m dnalm.genome build-conserved-index "$@" ;;
  variants)         python scripts/build_variants.py "$@" ;;
  gates)            bash tests/gate_all.sh "$@" ;;
  # IMPORTANT: exec, not a plain call. SLURM sends SIGTERM to this script, and
  # without exec the signal stops at bash while python keeps running until
  # SIGKILL, so the handler never fires, no checkpoint is written, and the
  # walltime kill loses the run instead of pausing it. Stage 6's check D
  # catches exactly this.
  pretrain)         exec python -m dnalm.pretrain "$@" ;;
  finetune)         exec python -m dnalm.finetune --arm "$@" ;;
  backup)           python -m dnalm.backup "$@" ;;
  zeroshot)
    ck="${1:?usage: ./run.sh zeroshot CHECKPOINT.pt|ENCODER[=CHECKPOINT] [split]}"; shift
    python - "$ck" "$@" <<'PY'
import os, sys
from dnalm.encoders import load_encoder, parse_spec
from dnalm.genome import Genome, GenomeConfig
from dnalm.variants import load
from dnalm.evaluate import zero_shot_llr, evaluate, format_table, phylop_baseline

ck = sys.argv[1]
split = sys.argv[2] if len(sys.argv) > 2 else "test"
# A bare file path is one of our checkpoints; anything else is an encoder spec.
model = load_encoder("dnalm", ck) if os.path.isfile(ck) else load_encoder(*parse_spec(ck))
g = Genome(GenomeConfig(split=split))
v = load(split=split)
print(f"{len(v):,} variants, split={split}")

print(f"\n=== {ck}, zero-shot LLR ===")
print(format_table(evaluate(zero_shot_llr(model, g, v), v)))

print("\n=== phyloP baseline (the one we expect to lose to) ===")
print(format_table(evaluate(phylop_baseline(v, g), v)))
PY
    ;;
  *) echo "unknown command: $cmd" >&2; exit 2 ;;
esac
