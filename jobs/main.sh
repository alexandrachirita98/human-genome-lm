#!/bin/bash
#SBATCH --job-name=dnalm-main
#SBATCH --partition=ucsx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4000
#SBATCH --time=12:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=logs/%x-%j.out

# Submit once with "start". After confirming the previous job stopped and
# checking ckpt_last.pt's step, submit manually with "resume".
set -euo pipefail
module load libraries/cuda-13 2>/dev/null || true
source "$HOME/envs/dnalm/bin/activate"
cd "${SLURM_SUBMIT_DIR:?}"
for input in data/corpus/index.json data/raw/phyloP.bw data/raw/phastCons.bw; do
    [[ -r "$input" ]] || { echo "Missing $input" >&2; exit 1; }
done

out=runs/main
mkdir -p runs
exec 9>runs/main.lock
flock -n 9 || { echo "Main run already active" >&2; exit 1; }
args=()
case "${1:-}" in
    start)
        [[ ! -e "$out" ]] || { echo "$out already exists" >&2; exit 1; }
        ;;
    resume)
        [[ -s "$out/ckpt_last.pt" ]] || { echo "Missing recovery checkpoint" >&2; exit 1; }
        [[ ! -e "$out/ckpt_final.pt" ]] || { echo "Run already complete" >&2; exit 1; }
        args+=(--resume)
        ;;
    *) echo "usage: sbatch jobs/main.sh start|resume" >&2; exit 2 ;;
esac
echo "job=$SLURM_JOB_ID node=$(hostname) mode=$1"
sha256sum jobs/main.json
python -c 'import torch; assert torch.cuda.is_available() and "A100" in torch.cuda.get_device_name(), "A100 required"'

# Warm the node page cache sequentially before the trainer starts random reads.
time cat data/corpus/chr*.u8 data/raw/phyloP.bw data/raw/phastCons.bw > /dev/null

# exec lets the batch SIGTERM reach the trainer during the 15-minute margin.
exec python -m dnalm.pretrain --config jobs/main.json --out "$out" "${args[@]}"
