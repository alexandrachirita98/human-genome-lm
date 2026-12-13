#!/bin/bash
#SBATCH --job-name=dnalm-drill
#SBATCH --partition=ucsx,dgxa100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --signal=B:TERM@120

# Recovery drill (ticket 05): a smoke-size model that checkpoints every minute
# (jobs/recovery_drill.json), so a pause, an abrupt stop or a restore runs on
# the real launch path in minutes and with a few MB of disk.
#
#   sbatch jobs/recovery_drill.sh runs/drill-a                       fresh
#   sbatch jobs/recovery_drill.sh runs/drill-a --resume              continue
#   sbatch jobs/recovery_drill.sh runs/drill-a --resume --max-hours 0.05
#   RESTORE_FROM=<copies dir> sbatch jobs/recovery_drill.sh runs/drill-r --resume
#
# Without --max-hours the run is paused by Slurm itself: --signal=B:TERM@120
# sends SIGTERM to this script two minutes before the 10-minute limit, the
# walltime path the main run relies on.
set -euo pipefail

module load libraries/cuda-13 2>/dev/null || true
source "$HOME/envs/dnalm/bin/activate"

cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")/..}"
mkdir -p logs
test -f data/corpus/index.json || { echo "NO CORPUS at $(pwd)/data/corpus"; exit 1; }

OUT="${1:?usage: sbatch jobs/recovery_drill.sh RUN_DIR [pretrain args...]}"; shift
CONFIG=jobs/recovery_drill.json
if [[ -n "${RESTORE_FROM:-}" ]]; then
  # The workstation copy seeds a CLEAN run directory; restore refuses
  # otherwise, and checks the copy against this clone's corpus. Training keeps
  # the drill config: the restored config.json drops per-job settings, and the
  # drill needs its one-minute checkpoint cadence (resume checks the rest).
  python -m dnalm.backup restore --dest "$RESTORE_FROM" --out "$OUT" --corpus data/corpus
fi
echo "drill out=$OUT config=$CONFIG args=$* job=$SLURM_JOB_ID"
python -c "import torch; assert torch.cuda.is_available(), 'NO GPU'"

# exec, so Slurm's SIGTERM reaches python and becomes a checkpointed pause.
exec python -m dnalm.pretrain --config "$CONFIG" --out "$OUT" "$@"
