#!/bin/bash
#SBATCH -J dnalm-ft-caduceus
#SBATCH -p ucsx
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem-per-cpu=4000
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "$HOME/envs/dnalm/bin/activate"
echo "node $(hostname)  job $SLURM_JOB_ID  start $(date)"
python -c "import torch; assert torch.cuda.is_available(), 'NO GPU'"
test -f data/variants/clinvar.parquet
# Frozen body, the script's full defaults: 3 seeds x 5 epochs. The body's
# pooled embeddings are computed once and cached under data/cache/finetune.
# Each finished seed is saved under runs/finetune, so resubmitting after a
# walltime kill trains only the seeds that had not finished.
exec ./run.sh finetune caduceus --mode frozen
