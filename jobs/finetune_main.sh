#!/bin/bash
#SBATCH -J dnalm-ft-main
#SBATCH -p ucsx
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem-per-cpu=4000
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out

# Frozen-head arm for our own body: the main run's final checkpoint, with the
# settings the random, Caduceus and NTv2 arms used (the script's defaults:
# 3 seeds x 5 epochs, batch 32, head LR 1e-3, 1,024-base window, 192-base pool).
#
#   sbatch jobs/finetune_main.sh                    # runs/main/ckpt_final.pt
#   sbatch jobs/finetune_main.sh runs/main/ckpt_step160000.pt   # a curve snapshot
#
# Unlike the random control, this body is the same for every seed, so one job
# pools the embeddings once and trains the three heads on them. The pooled
# cache stays in RAM (--cache-dir ""): on disk it is ~3 GB, and home sat at
# 43 of 50 GB with the main run's checkpoints still growing. Each finished
# seed is kept under runs/finetune; resubmitting after a walltime kill
# re-pools once and trains only the seeds that had not finished. A different
# checkpoint has a different sha256, so its seeds never mix with the final
# run's.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source "$HOME/envs/dnalm/bin/activate"
echo "node $(hostname)  job $SLURM_JOB_ID  start $(date)"
python -c "import torch; assert torch.cuda.is_available(), 'NO GPU'"
test -f data/variants/clinvar.parquet

ckpt="${1:-runs/main/ckpt_final.pt}"
# ckpt_final.pt exists only once the 800,000-step schedule completed. Refuse
# ckpt_last.pt: resumed pretraining overwrites it in place.
[[ -s "$ckpt" ]] || { echo "Missing checkpoint $ckpt (main run not complete?)" >&2; exit 1; }
[[ "$(basename "$ckpt")" != ckpt_last.pt ]] || {
    echo "Use ckpt_final.pt or a ckpt_step*.pt snapshot, not ckpt_last.pt" >&2; exit 1; }
sha256sum "$ckpt"

# Auto extraction chose 512 for this 32.5M body and exhausted a 40 GB A100
# (the random arm, same architecture); 128 is the size that arm completed with.
exec ./run.sh finetune dnalm --checkpoint "$ckpt" --mode frozen \
  --cache-batch-size 128 --cache-dir ""
