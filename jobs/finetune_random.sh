#!/bin/bash
#SBATCH -J dnalm-ft-random
#SBATCH -p ucsx
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem-per-cpu=4000
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%A_%a.out
#SBATCH --array=1-3
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "$HOME/envs/dnalm/bin/activate"
echo "node $(hostname)  job $SLURM_JOB_ID  start $(date)"
python -c "import torch; assert torch.cuda.is_available(), 'NO GPU'"
test -f data/variants/clinvar.parquet
# The random-initialization control for the chromosome-split comparison: the
# main run's untrained 32.5M body, frozen, with the supervised settings the
# archived Caduceus arm used (the script's defaults: 5 epochs, batch 32, head
# LR 1e-3, 1,024-base window). One array task per seed, because each seed
# pools 1.44M training variants through its own body.
#
# Each task writes its seed to runs/finetune and a one-seed
# results/finetune/random_frozen_frac100_split.json. Once all three finish,
# rerun with --seeds 1,2,3 (no GPU; it only reuses the stored seeds) to write
# the three-seed result:
#   sbatch -p haswell -c 2 -t 00:20:00 --dependency=afterok:<array job id> \
#     --wrap 'source $HOME/envs/dnalm/bin/activate && ./run.sh finetune random --mode frozen --seeds 1,2,3'
exec ./run.sh finetune random --mode frozen --seeds "${SLURM_ARRAY_TASK_ID:?submit as an array job}"
