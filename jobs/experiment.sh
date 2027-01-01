#!/bin/bash
#SBATCH --job-name=dnalm-exp
#SBATCH --partition=ucsx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --signal=B:TERM@300

# One delta-step experiment. The knobs come from dnalm/experiments.py, so the
# shell never carries scientific content and `sacct` history is not the record.
#
#   EXP=conservation sbatch jobs/experiment.sh
set -euo pipefail
PROJ=$HOME

module load libraries/cuda-13 2>/dev/null || true
source $PROJ/envs/dnalm/bin/activate

# Run from the directory this script was submitted FROM, not a hardcoded path.
# Several copies of this repo exist on this account and only one has data/;
# a hardcoded `cd` sent pilot job 324297 to a clone with no corpus and all three
# array tasks died after reaching the GPU. Same failure mode applies here.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")/..}"
echo "cwd=$(pwd)"
mkdir -p logs results

test -f data/corpus/index.json || {
  echo "NO CORPUS at $(pwd)/data/corpus/index.json"
  echo "  submit from the repo that has data/, or symlink it in."
  exit 1
}

EXP="${EXP:?set EXP, e.g. EXP=conservation. Names: $(python -m dnalm.experiments list | awk '{print $1}' | tr '\n' ' ')}"
OUT="runs/exp-$EXP"

FLAGS=$(python -m dnalm.experiments flags "$EXP")
HOURS=$(python -m dnalm.experiments hours "$EXP")

# The msa-input arm reads an alignment track the other arms do not need. Without
# it the run would start, sample MISSING everywhere and report the result as an
# alignment arm.
if [[ "$FLAGS" == *--msa* ]]; then
  test -f data/msa/index.json || {
    echo "NO MSA TRACK at $(pwd)/data/msa/index.json"
    echo "  scripts/download_msa.sh data/msa chr21 chr22"
    echo "  python scripts/build_msa.py --maf data/msa/chr21.maf.gz --chrom chr21"
    exit 1
  }
fi

# The LR schedule is a cosine over --steps, so --steps must be REACHABLE or the
# run never anneals and trains at constant peak LR. 5.62 steps/s is what the
# OLD code ran at, so this gives 50,580 steps: the budget the first five arms
# trained on. It stays fixed on purpose. The code is faster now (8.35 steps/s
# at window 1024, 5.65 at 4096, results/profile_a100_326666_flash.log), and
# deriving --steps from the new speed would give new arms more steps than the
# old ones, so the arms would no longer be comparable.
STEPS=$(python -c "print(int(5.62 * $HOURS * 3600))")
# --max-hours is only the safety net that makes a walltime kill a clean pause.
# MAX_HOURS widens it for an arm whose 50,580 steps land close to $HOURS
# (context-4kb: ~2.49 h), so a slow start cannot cut the cosine short. It must
# stay under the 03:30 SBATCH --time above.
MAX_HOURS="${MAX_HOURS:-$HOURS}"

echo "=============================================="
echo "experiment  $EXP"
echo "flags       $FLAGS"
echo "hours       $HOURS   (max-hours $MAX_HOURS)"
echo "steps       $STEPS   (reachable, so the cosine completes)"
echo "node        $(hostname)   job $SLURM_JOB_ID"
echo "git         $(git rev-parse --short HEAD 2>/dev/null || echo unavailable)"
echo "=============================================="

python -c "import torch; assert torch.cuda.is_available(), 'NO GPU'"
df -h . | tail -1                # quota canary on the fs we WRITE to, not $HOME

# Resume if a checkpoint exists. Same command either way, which is what lets a
# walltime kill be a pause rather than a lost run.
RESUME=""
[[ -f "$OUT/ckpt_last.pt" ]] && RESUME="--resume"
echo "resume: ${RESUME:-<fresh start>}"

# exec: SLURM sends SIGTERM to the batch script. Without exec the signal stops
# at bash while python runs to SIGKILL, the handler never fires, no checkpoint
# is written and a walltime kill LOSES the run instead of pausing it.
# Flag order: $FLAGS comes last so an experiment that overrides --batch-size or
# --window wins. Argparse takes the last occurrence.
# shellcheck disable=SC2086
exec python -m dnalm.pretrain \
  --out "$OUT" \
  --corpus data/corpus \
  --layers 10 --hidden 512 --batch-size 32 \
  --steps "$STEPS" --max-hours "$MAX_HOURS" \
  --seed "${SEED:-1}" \
  $FLAGS $RESUME
