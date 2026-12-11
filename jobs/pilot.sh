#!/bin/bash
#SBATCH --job-name=dnalm-pilot
#SBATCH --partition=ucsx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-2

# Three model sizes, one hour each, to pick the main-run config from measured
# throughput rather than a FLOP estimate.
set -euo pipefail
PROJ=$HOME

module load libraries/cuda-13 2>/dev/null || true
# Activating the env is what a non-interactive shell will NOT do for you.
# Forgetting this line is the single most common batch-script bug.
source $PROJ/envs/dnalm/bin/activate

# Run from the directory this script was submitted FROM, not a hardcoded path.
# There are several copies of this repo on this account and only one has data/;
# a hardcoded `cd` sent job 324297 to a clone with no corpus, where all three
# array tasks died on `data/corpus/index.json` after reaching the GPU.
# SLURM_SUBMIT_DIR is where sbatch was invoked, which is the copy you meant.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")/..}"
echo "cwd=$(pwd)"
mkdir -p logs

# Fail now, with a clear message, instead of a traceback 40 lines down.
test -f data/corpus/index.json || {
  echo "NO CORPUS at $(pwd)/data/corpus/index.json"
  echo "  submit from the repo that has data/, or symlink it in."
  exit 1
}

# (layers, hidden, window, batch): three points on the size axis.
# Batch shrinks as the model grows so memory stays inside 40 GB.
CONFIGS=("6 384 1024 64" "10 512 1024 32" "12 768 2048 12")
read -r LAYERS HIDDEN WINDOW BATCH <<< "${CONFIGS[$SLURM_ARRAY_TASK_ID]}"
OUT="runs/pilot-L${LAYERS}-H${HIDDEN}-W${WINDOW}"

echo "pilot $SLURM_ARRAY_TASK_ID: layers=$LAYERS hidden=$HIDDEN window=$WINDOW batch=$BATCH"
echo "node=$(hostname) job=$SLURM_JOB_ID"

# Fail in ten seconds instead of crawling on CPU for ninety minutes.
python -c "import torch; assert torch.cuda.is_available(), 'NO GPU'"
df -h . | tail -1                # quota canary on the fs we WRITE to, not $HOME

# --steps is deliberately unreachable: --max-hours is what ends the run, so all
# three configs get exactly the same wall clock and the comparison is fair.
python -m dnalm.pretrain \
  --out "$OUT" \
  --corpus data/corpus \
  --layers "$LAYERS" --hidden "$HIDDEN" --window "$WINDOW" --batch-size "$BATCH" \
  --steps 100000000 --max-hours 1.0
