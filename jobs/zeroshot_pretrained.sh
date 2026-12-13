#!/bin/bash
#SBATCH --job-name=dnalm-zs
#SBATCH --partition=ucsx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4000
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

# Zero-shot LLR on the chr22 test variants for models we did not pretrain
# (Caduceus, NTv2 50M), plus our context-4kb arm when its checkpoint is available. Inference only: no weights change.
#
#   sbatch jobs/zeroshot_pretrained.sh
#
# Score each checkpoint independently and write directly to its own files.
set -euo pipefail

source "$HOME/envs/dnalm/bin/activate"
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")/..}"
echo "cwd=$(pwd)  node $(hostname)  job ${SLURM_JOB_ID:-local}  start $(date)"
mkdir -p logs results/zeroshot
python -c "import torch; assert torch.cuda.is_available(), 'NO GPU'"
test -f data/corpus/index.json || { echo "NO CORPUS at $(pwd)/data/corpus"; exit 1; }
test -f data/variants/clinvar.parquet || { echo "NO VARIANTS at $(pwd)/data/variants"; exit 1; }

score() {
  local name=$1; shift
  echo; echo "================ $name ================"
  if ! python scripts/score_runs.py "$@" --out-prefix "results/zeroshot/$name"; then
    echo "!! $name failed, see above"; failed=1
  fi
}

failed=0
score caduceus --encoder caduceus
score ntv2-50m --encoder ntv2
if [[ -f runs/exp-context-4kb/ckpt_last.pt ]]; then
  score context-4kb runs/exp-context-4kb
fi

echo; echo "done $(date)"; ls -l results/zeroshot
exit $failed
