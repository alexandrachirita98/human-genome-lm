#!/bin/bash
#SBATCH -J dnalm-ft-ntv2
#SBATCH -p ucsx
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem-per-cpu=4000
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "$HOME/envs/dnalm/bin/activate"
echo "node $(hostname)  job $SLURM_JOB_ID  start $(date)"
python -c "import torch; assert torch.cuda.is_available(), 'NO GPU'"
test -f data/variants/clinvar.parquet
# Frozen NTv2 50M body (the wrapper default checkpoint, the same one scored
# zero-shot), with the settings the Caduceus and random-weights arms used: the
# script's defaults, 3 seeds x 5 epochs, 1,024-base window, 192-base pool.
# The pooled embeddings are computed once and cached under data/cache/finetune
# (about 3 GB: NTv2 is 512 wide). Each finished seed is saved under
# runs/finetune, so resubmitting after a walltime kill trains only the seeds
# that had not finished.
exec ./run.sh finetune ntv2 --mode frozen
