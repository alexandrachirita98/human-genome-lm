#!/bin/bash
# One entry point for every stage. The SLURM scripts call this, so a cluster run
# and a laptop run are the same command.
#
#   ./run.sh corpus                 build the memmap corpus from hg38
#   ./run.sh conserved-index        build the conserved-window index
#   ./run.sh variants               build the ClinVar table
#   ./run.sh gates                  every stage gate, in dependency order
#   ./run.sh pretrain [args...]     stage-1 pre-training
#   ./run.sh zeroshot CKPT|ENCODER [--split S] [--tag NAME] [--no-average-rc]
#                                   zero-shot LLR: a .pt file, or caduceus, ntv2=HF_ID, ...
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
  # exec, not a plain call. SLURM sends SIGTERM to this script, and without
  # exec the signal stops at bash while python keeps running until SIGKILL, so
  # the handler never fires, no checkpoint is written, and the walltime kill
  # loses the run instead of pausing it. tests/gate_pretrain.sh covers this.
  pretrain)         exec python -m dnalm.pretrain "$@" ;;
  finetune)         exec python -m dnalm.finetune --arm "$@" ;;
  backup)           python -m dnalm.backup "$@" ;;
  zeroshot)
    ck="${1:?usage: ./run.sh zeroshot CHECKPOINT.pt|ENCODER[=CHECKPOINT] [--split S] [--tag NAME] [--no-average-rc] [--msa DIR]}"; shift
    python - "$ck" "$@" <<'PY'
import argparse, json, os
from pathlib import Path

from dnalm.encoders import load_encoder, parse_spec
from dnalm.genome import Genome, GenomeConfig
from dnalm.variants import load
from dnalm.evaluate import zero_shot_llr, evaluate, format_table, phylop_baseline

ap = argparse.ArgumentParser(prog="run.sh zeroshot")
ap.add_argument("checkpoint")
ap.add_argument("--split", default="test")
ap.add_argument("--tag", help="also write results/zeroshot/<tag>.json")
# The RC ablation. Averaging both strands is what every reference paper does, so
# turning it off is how we measure what the averaging bought.
ap.add_argument("--no-average-rc", action="store_true")
ap.add_argument("--msa", default=None, help="MSA track root, for the msa-input arm")
a = ap.parse_args()

ck = a.checkpoint
# A bare file path is one of our checkpoints; anything else is an encoder spec.
model = load_encoder("dnalm", ck) if os.path.isfile(ck) else load_encoder(*parse_spec(ck))
g = Genome(GenomeConfig(split=a.split, msa=a.msa))
v = load(split=a.split)
print(f"{len(v):,} variants, split={a.split}, average_rc={not a.no_average_rc}")

scores = zero_shot_llr(model, g, v, average_rc=not a.no_average_rc)
rows = evaluate(scores, v)
print(f"\n=== {ck}, zero-shot LLR ===")
print(format_table(rows))

pb = evaluate(phylop_baseline(v, g), v)
print("\n=== phyloP baseline (the one we expect to lose to) ===")
print(format_table(pb))

if a.tag:
    # Same shape scripts/score_runs.py writes, so the step-5 comparison and
    # scripts/ladder.py read either file the same way.
    out = Path("results/zeroshot") / f"{a.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    allrow = next(r for r in rows if r["stratum"] == "all")
    pbrow = next(r for r in pb if r["stratum"] == "all")
    out.write_text(json.dumps([
        {"experiment": a.tag, "average_rc": not a.no_average_rc, **allrow},
        {"experiment": "phyloP (baseline)", **pbrow},
    ], indent=2))
    (out.parent / f"{a.tag}_by_stratum.json").write_text(json.dumps(
        {a.tag: rows, "phyloP (baseline)": pb}, indent=2))
    print(f"\nwrote {out}")
PY
    ;;
  *) echo "unknown command: $cmd" >&2; exit 2 ;;
esac
