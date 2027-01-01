# Runbook

How to set up, run, and recover every stage of `human-genome-lm`: a small DNA
language model pretrained on hg38 and scored zero-shot on ClinVar variants.

Every stage goes through one entry point, `./run.sh <command>`. The SLURM
scripts in `jobs/` call the same entry point, so a local run and a cluster run
are the same command.

## Pipeline

1. Download hg38 (soft-masked) and the phyloP / phastCons 470-way bigWigs.
2. Build the uint8 memmap corpus and the conserved-window index.
3. Build the ClinVar variants table.
4. Run the nine stage gates.
5. Pretrain: the pilot, then the delta-step experiments.
6. Score runs zero-shot against the phyloP baseline; optionally fine-tune.
7. Plot results.

## Repository layout

| Path | Holds |
| --- | --- |
| `dnalm/` | Package: genome sampler, model, pretrain, evaluate, finetune, encoders (Caduceus, NTv2) |
| `scripts/` | Data download and build, scoring, plots, throughput, profiling |
| `jobs/` | Slurm scripts for pilot, pretraining, public zero-shot and frozen-head fine-tuning (Caduceus, NTv2, random weights) |
| `tests/` | Unit tests and stage gates (`gate_all.sh`) |
| `notebooks/` | Dataset analysis notebooks (see `notebooks/README.md`) |
| `results/` | `experiments.json`, per-stratum results, `pilot_decision.md`, plots |
| `data/` | `raw/`, `corpus/`, `corpus_smoke/`, `variants/` (gitignored) |
| `runs/` | Checkpoints and logs per run (gitignored) |

## Setup

### Local machine (CPU or GPU)

Python 3.10 or newer; 3.11 is what the local setup is tested with.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt -e '.[train,dev]'
source .venv/bin/activate
```

With an NVIDIA GPU, use the CUDA torch index instead (for example
`https://download.pytorch.org/whl/cu121`).

`./setup.sh` installs only the notebook environment and registers the
**Genomics Project** Jupyter kernel. `./setup.sh --force` rebuilds `.venv`.

### UPB cluster (fep, SLURM)

Build the environment inside a GPU job, never on the fep front end:

```bash
srun --partition=ucsx --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=01:00:00 --pty bash
bash setup_cluster.sh
```

- The venv lives at `~/envs/dnalm` (override with `ENV_DIR`).
- Torch comes from the PyTorch CUDA index, not `requirements.txt`
  (override the tag with `CUDA_TAG`, default `cu121`).
- Access guide: <https://guides.upb.ro/docs/grid/grid-access>.

### Data

| Data | Command | Size |
| --- | --- | --- |
| hg38, soft-masked | `bash scripts/download_hg38.sh` | ~1 GB gzipped |
| phyloP + phastCons 470-way | `bash scripts/download_conservation.sh` | 10.7 + 4.7 GiB |
| Smoke genome (chr21, chr22) | already in `data/raw/` locally | ~97.5M bases |

Both conservation tracks must be 470-way. Mixing depths multiplies scores
calibrated on different species sets and nothing errors. Verify with
`python scripts/check_bigwigs.py`.

## Running

Activate the venv first; `run.sh` warns if none is active.

| Command | Does |
| --- | --- |
| `./run.sh corpus` | Build the memmap corpus from hg38 into `data/corpus/` |
| `./run.sh conserved-index` | Build the conserved-window index |
| `./run.sh variants` | Build the ClinVar table in `data/variants/` |
| `./run.sh gates` | All nine stage gates in dependency order (~2 min, no GPU) |
| `./run.sh pretrain [args]` | Stage-1 pretraining (`python -m dnalm.pretrain`) |
| `./run.sh zeroshot CKPT\|ENCODER [--split S] [--tag NAME] [--no-average-rc] [--msa DIR]` | Zero-shot LLR on variants plus the phyloP baseline. Takes a `.pt` file, `caduceus`, or `ntv2=HF_ID`. `--tag` writes `results/zeroshot/<tag>.json`; `--no-average-rc` is the strand ablation |
| `./run.sh finetune ARM [args]` | Stage-2 fine-tuning |

`python -m dnalm.pretrain --help` lists every pretraining flag.

### Smoke run (local, minutes)

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 ./run.sh pretrain \
  --smoke --no-conservation --corpus data/corpus_smoke --out runs/local-smoke
```

### Cluster: pilot and experiments

Submit from the clone that holds `data/`. Jobs `cd` to `SLURM_SUBMIT_DIR`.

```bash
CORPUS=data/corpus ./tests/gate_all.sh    # preflight; do not request a GPU if this fails
mkdir -p logs
sbatch jobs/pilot.sh                      # 3 model sizes, 1 h each
EXP=conservation sbatch jobs/experiment.sh
EXP=context-4kb MAX_HOURS=3.0 sbatch jobs/experiment.sh
sbatch jobs/zeroshot_pretrained.sh
sbatch jobs/finetune_caduceus.sh
sbatch jobs/finetune_random.sh            # random-init control, one task per seed
sbatch jobs/finetune_ntv2.sh              # frozen NTv2 50M head, same settings
```

Experiments are defined in `dnalm/experiments.py`
(`python -m dnalm.experiments list`):

| Experiment | Flags | Hours |
| --- | --- | --- |
| `baseline` | `--no-conservation --sampling uniform` | 2.5 |
| `conservation` | `--sampling uniform` | 2.5 |
| `repeat-ablation` | `--sampling uniform --repeat-weight 1.0` | 2.5 |
| `conserved-windows` | `--sampling conserved` | 2.5 |
| `no-rc` | `--no-conservation --sampling uniform --no-rc-augment` | 2.5 |
| `context-4kb` | `--no-conservation --sampling uniform --window 4096 --batch-size 8` | 2.5 |

`experiment.sh` keeps the original 50,580-step target, derived from 5.62 steps/s so the cosine LR
schedule completes, and resumes from `runs/exp-$EXP/ckpt_last.pt` when one
exists. Resubmitting the same command continues a killed run.
Each job gets its own `--max-hours` allowance, measured from that job's start;
`train_hours` in `run.json` is the run's cumulative training time. A resume
fails before training if the checkpoint is missing, unreadable, or was trained
with different run settings. Only the per-job settings `max_hours`, `stop_at`
and `ckpt_every_min` may change, and the corpus may move to another path if
its `index.json` is identical.
The context-4kb command gives the longer-window run extra time to reach that
step target. Checkpoints stay under `runs/`; zero-shot reports for public models
go to `results/zeroshot/` and frozen-head reports (Caduceus, NTv2, random weights) go to `results/finetune/`.
Submit the zero-shot job after context-4kb finishes if its score is needed.

Main config (from `results/pilot_decision.md`): 10 layers, hidden 512,
window 1024, batch 32, 32.5M parameters, on an A100-PCIE-40GB.

### Main run

Use `mkdir -p logs` and `sbatch jobs/main.sh start` from the cluster clone
with the full data. The job warms the page cache by reading all chromosome
files and both tracks sequentially before training. Each 12-hour allocation
allows 11.75 trainer hours, with a second stop signal five minutes before
walltime. After the [manual handoff](#manual-handoff-between-allocations),
use `sbatch jobs/main.sh resume`. Both modes use `jobs/main.json` and
`runs/main`. Check the config hash printed by each job.

The fixed 800,000-step cosine schedule takes about 27 hours at the measured
8.24 steps/s. Verify the actual `train_hours` and `status` in `run.json`.
Reserve 3 GB for four intermediate snapshots, the final model, the latest
30-minute recovery checkpoint and a staged write (about 390 MB per file).
Workstation backups cover the recovery checkpoint and metrics. Copy the
intermediate snapshots separately to preserve them through a storage loss.

After completion, score the five saved models together on a GPU.

```bash
python scripts/score_runs.py \
  --encoder dnalm=runs/main/ckpt_step160000.pt \
  --encoder dnalm=runs/main/ckpt_step320000.pt \
  --encoder dnalm=runs/main/ckpt_step480000.pt \
  --encoder dnalm=runs/main/ckpt_step640000.pt \
  --encoder dnalm=runs/main/ckpt_final.pt \
  --out-prefix results/main_curve
```

Read AUROC and AUPRC by checkpoint path from `results/main_curve.json`.
For validation loss, use the `val_loss` rows in `runs/main/metrics.jsonl`
indexed by step. The scorer leaves training fields empty for encoder paths.

## After a run

| Task | Command |
| --- | --- |
| Score runs (val loss, perplexity, bits per base, AUPRC, per stratum) | `python scripts/score_runs.py runs/exp-*` |
| Score a pretrained encoder alongside | `python scripts/score_runs.py --encoder caduceus --out-prefix results/zeroshot/caduceus` |
| Plot results | `python scripts/plot_results.py --results-dir results --out results/plots [--pdf]` |
| Throughput and genome passes from logs | `python scripts/throughput.py runs/pilot-*` |
| Profile training steps | `python scripts/profile_step.py --corpus data/corpus_smoke --smoke` |
| Resume a stopped run (same flags as the first job; `--max-hours` may change) | `./run.sh pretrain <same flags> --out runs/<name> --resume` |
| Check whether a run paused or completed | `cat runs/<name>/run.json` (`status`, `step`, `train_hours`, `final_checkpoint`) |
| Watch a cluster job | `squeue -u $USER`, then `tail -f logs/dnalm-exp-<jobid>.out` |

### Workstation checkpoint backup and restore

Shared cluster storage holds the fast recovery point. The workstation keeps a
verified copy on its project disk so that a shared-storage outage does not
lose the run (`docs/adr/0001-training-recovery.md`). The workstation pulls the
copy, so an offline workstation never leaves a half-written file on either
side. Set the source and destination once, using your own ssh config alias
and paths:

```bash
export DNALM_BACKUP_RUN='<cluster-alias>:<repo-on-cluster>/runs/main'   # or a local path
export DNALM_BACKUP_DEST="$HOME/<project-disk>/backups/main"
```

| Task | Command |
| --- | --- |
| Copy if due (two hours of training since the last copy, or a checkpoint saved at a clean pause or completion) | `./run.sh backup push` |
| Copy now even if not due | `./run.sh backup push --force` |
| Show the recovery point and kept copies | `./run.sh backup status` |
| Restore into a clean run directory | `./run.sh backup restore --out runs/main-restored --corpus data/corpus` |
| Continue training from the restored copy | `./run.sh pretrain --config runs/main-restored/config.json --out runs/main-restored --resume` |

Run `push` from cron every two hours of wall clock while the main run trains,
for example `0 */2 * * * cd <repo> && .venv/bin/python -m dnalm.backup push`.
The due check reads the checkpoint's cumulative training time, so gaps between
allocations do not trigger copies. An unchanged checkpoint is skipped after a
remote `sha256sum`, without transferring it.

How a copy is published:

1. The checkpoint downloads into a `.staging-*` directory under the destination.
2. Its sha256 must match the source both before and after the transfer. A
   mismatch means the transfer broke or `pretrain` replaced `ckpt_last.pt`
   during the copy. The checkpoint must also load.
3. The run's `metrics.jsonl` is copied next to it, cut to its last complete
   line (`pretrain` appends to it while training, so it may run past the
   checkpoint's step; resume truncates that).
4. The copy is renamed to `step_<step>/` with `manifest.json`, which holds
   the training config, the sha256 of the checkpoint, of `metrics.jsonl` and
   of the corpus `index.json`, and `config.json`.
5. `recovery_point.json` is rewritten atomically with the step, the training
   hours and the UTC copy time. Only then is the oldest copy deleted, so two
   verified copies remain.

A failed, interrupted or unreachable transfer exits non-zero and prints the
unchanged recovery point. The next `push` removes its staging directory.
`restore` refuses a non-empty `--out`, a checkpoint or `metrics.jsonl` whose
sha256 no longer matches, and a `--corpus` whose `index.json` differs from the
recorded one. It restores the learning curve with the checkpoint, keeps the
target steps and LR schedule, and drops the copied job's per-job settings
(`max_hours`, `stop_at`, `ckpt_every_min`): pass `--max-hours` to the resuming
job as for any other allocation.

### Manual handoff between allocations

The main run continues across jobs by hand: no automatic requeue. One writer
per run directory, and the same config every time. Each handoff:

1. **Confirm the old job has stopped.** `squeue -u $USER` no longer lists it
   and `sacct -j <old-id> -o JobID,State,Elapsed,ExitCode` shows a final
   state. Never submit while the old job may still write the run directory.
2. **Identify the recovery step.** `cat runs/<name>/run.json`:
   - `paused` or `complete`: the job saved on its way out; `step` is the
     recovery step.
   - `running`: the job died abruptly (node loss, `SIGKILL`, out of memory).
     The recovery step is the newest periodic checkpoint, the last
     `[ckpt] step N` line in `logs/<job>.out`. Up to 30 minutes since then
     are retrained. A leftover `ckpt_last.pt.tmp` is an interrupted save;
     resume ignores it and the next save overwrites it.
   - `complete` ends the run: `ckpt_final.pt` is the final model. Do not
     resubmit.
3. **Copy it to the workstation** (on the workstation): `./run.sh backup push`.
   A checkpoint saved at a clean pause or completion is copied at once; after
   an abrupt stop, `--force` copies the periodic checkpoint. Note the
   `recovery_point.json` step and time as the last verified workstation
   recovery point.
4. **Check the live walltime cap** (`sacctmgr -nP show assoc user=$USER
   format=maxwall`) and set the job's `--time` and `--max-hours` below it,
   leaving time for the final checkpoint and validation.
5. **Resubmit the same command with `--resume`.** In the new log, confirm
   `✓ resumed from runs/<name>/ckpt_last.pt at step N` with N equal to the
   step from step 2, then a `[ckpt]` or loss line past N. After an abrupt
   stop, `[resume] dropped K metrics records past step N` is expected.

If shared storage has lost the run directory, restore the workstation copy
into a clean directory on the cluster instead (table above), copying the
backup directory to the cluster first if the restore runs there, then resume
from that directory. `jobs/recovery_drill.sh` exercises every path above in
minutes; the last drill is recorded in `results/recovery_drill.md`.

## Verified UPB runs

| Slurm job | Stage | Partition | Elapsed |
| --- | --- | --- | --- |
| 326559 | Corpus and variants preparation | `haswell` | 00:42:37 |
| 326569, 326666 | A100 profiling, then Flash Attention profiling | `ucsx` | 00:08:40, 00:02:08 |
| 326697 | context-4kb pretraining | `ucsx` | 02:31:27 |
| 326902 | Public checkpoint zero-shot scoring | `ucsx` | 00:24:00 |
| 326913 | context-4kb zero-shot scoring | `ucsx` | 00:09:03 |
| 326747 | Frozen Caduceus, full ClinVar labels, 5 epochs × 3 seeds | `ucsx` | 02:31:43 |
| 327171 (tasks 1-3) | Frozen random-weights body, full ClinVar labels, 5 epochs, one seed per task | `ucsx` | 02:25:24, 02:24:53, 02:24:55 |
| 327859 | Frozen NTv2 50M, full ClinVar labels, 5 epochs × 3 seeds | `dgxa100` | 01:59:26 |
| 327101, 327102, 327104, 327106 | Recovery drill: pause, resume, restore, resume after `SIGKILL` | `dgxa100` | 00:01:25, 00:01:55, 00:00:22, 00:01:18 |

These jobs completed with exit code `0:0`. The context-4kb training config
and metrics are in `results/experiment/context-4kb/`. The fine-tuning runtime
includes shared embedding extraction and all three classifier seeds.

## Troubleshooting

First move when anything breaks: `CORPUS=data/corpus ./tests/gate_all.sh`. It
reports every failing gate in one pass.

| Symptom | Cause | Fix |
| --- | --- | --- |
| `NO CORPUS at .../data/corpus/index.json` | Job submitted from a clone without `data/` | `sbatch` from the clone that has `data/`, or symlink it in |
| `AssertionError: NO GPU` | No GPU allocated, or CPU torch wheel installed | Check `--gres=gpu:1`; reinstall torch from the CUDA index |
| `WARNING: no venv active` | Shell not activated | `source .venv/bin/activate` (cluster: `~/envs/dnalm/bin/activate`) |
| Walltime kill loses the run, no checkpoint | Python never receives SIGTERM | Keep `exec` in `run.sh`; keep `#SBATCH --signal=B:TERM@300` |
| Loss flat, LR never anneals | `--steps` unreachable, LR stays at peak | Set steps from measured steps/s x hours, as `experiment.sh` does |
| `FATAL: this is fep` | `setup_cluster.sh` run on the front end | Get an interactive job with `srun ... --pty bash` first |
| Disk full mid-run | Quota on the filesystem being written | Read the `df -h .` line in the job log; clean old `runs/` |
| Out of VRAM or RAM on a small local GPU | Batch or window too large | Lower `--batch-size` or `--window`, or use the cluster |
| Conservation gate skipped | No `data/raw/phyloP.bw` | `bash scripts/download_conservation.sh` |
| Gate 6 fails with `no data/raw/phyloP.bw` | The weighted loss cannot be gated without the bigWig | Download it, or set `GATE_ALLOW_NO_CONSERVATION=1` to gate only the uniform-loss arm (a laptop without the 15 GiB of tracks) |
| Gate 7 skipped | No `data/variants/clinvar.parquet` | `./run.sh variants` |
