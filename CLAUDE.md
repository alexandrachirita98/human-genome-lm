# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Small DNA masked language model pretrained on hg38, scored zero-shot (and fine-tuned) on ClinVar variant pathogenicity. Setup, data downloads, cluster jobs and troubleshooting are in `RUNBOOK.md`; contribution rules and commit format are in `CONTRIBUTING.md`. Cluster work uses the project skill `.claude/skills/upb-cluster`.

## Commands

Activate `.venv` first (`run.sh` warns if no venv is active).

```bash
OMP_NUM_THREADS=2 python -m pytest -q                         # unit tests; data-dependent ones skip
python -m pytest tests/test_genome.py -q                      # one file
python -m pytest tests/test_model.py::test_name -q            # one test
./run.sh gates                                                # all 8 stage gates, ~2 min, CPU
CORPUS=data/corpus ./tests/gate_all.sh                        # gates against the real corpus
OMP_NUM_THREADS=2 ./run.sh pretrain --smoke --no-conservation --corpus data/corpus_smoke --out runs/local-smoke
./run.sh zeroshot runs/<run>/ckpt_last.pt                     # or: caduceus | ntv2=HF_ID
python scripts/score_runs.py runs/exp-*                       # writes results/experiments.json
python -m dnalm.experiments list                              # experiment arms and their flags
```

No linter or formatter is configured. The `train` and `dev` extras in `pyproject.toml` hold torch/wandb and pytest; torch is installed from the PyTorch wheel index, not from `requirements.txt` (that file is the notebook environment).

## Architecture

**Single entry point.** `run.sh` dispatches every stage (corpus, conserved-index, variants, gates, pretrain, zeroshot, finetune). SLURM scripts in `jobs/` call the same commands. `pretrain` and `finetune` are launched with `exec` so SLURM's SIGTERM reaches Python and a walltime kill becomes a checkpointed pause; do not remove the `exec`.

**Contracts in `dnalm/interfaces.py`.** Four agreed interfaces, changed only by consensus: `GenomeSampler` (implemented by `genome.Genome`), `DnaEncoder` (`logits`, `embed`, `adapter_modules`; implemented by `model.py`, `caduceus.py`, `ntv2.py`), `VariantRow` (frozen column names, 1-based `pos`), and `evaluate()` returning `MetricsRow` per consequence stratum. A signature change must update every implementation.

**Token encoding** (`scripts/build_corpus.py`, `dnalm/genome.py`): uint8 ids, `ACGT -> 0-3`, `N -> 4`, `MASK -> 5`, soft-masked repeats `acgt -> 6-9`, `PAD -> 10`, vocab 11. Soft masking is preserved so repeats can be down-weighted. `RC_LUT` handles reverse-complement augmentation. Model logits are over 4 bases only.

**Splits are by chromosome, never random:** train chr1-20, X, Y; val chr21; test chr22. The smoke run uses chr21+chr22 only, so it validates on `test`. `data/corpus_mini` is the default corpus for the gates and some tests.

**Data flow:**
1. `build_corpus.py` turns the hg38 FASTA into per-chromosome memmaps plus `index.json` under `data/corpus/`.
2. `conserve.py` turns phyloP/phastCons 470-way bigWigs into per-position loss weights: `(repeat_weight if repeat else 1) x max(phyloP, 1) x (phastCons_7bp + 0.1)`. `repeat_weight` (default 0.1) is a deliberate experiment knob.
3. `genome.Genome` samples windows (length-proportional, or from the conserved-window index with `--sampling conserved`) and returns `(tokens, weights)`.
4. `pretrain.py` trains the MLM (`TrainConfig`/`ModelConfig`; `--config` JSON overrides any field). Writes `metrics.jsonl`, `ckpt_last.pt` and the run record `run.json` (`running`/`paused`/`complete`, cumulative `train_hours`) to `--out`, checkpoints every 30 min of wall-clock time, and resumes with `--resume`. A resume refuses a missing, unreadable or differently configured checkpoint before writing anything; `--max-hours` is per job, not per run.
5. `evaluate.zero_shot_llr` scores each variant as `-(log p(alt) - log p(ref))` at the variant position; `phylop_baseline` is the reference to beat. Metrics are AUROC/AUPRC with bootstrap CIs per stratum, and `pos_rate` must be reported next to AUPRC.
6. `finetune.py` (stage 2): the encoder runs on ref and alt, mean-pools around the variant, concatenates `[ref; alt]` and feeds an MLP head. Arms differ only in body weights (`random` / public `caduceus`, `ntv2` / our `dnalm`). Modes are `frozen`, `adapter` and `full`.

**Encoder registry (`dnalm/encoders.py`).** Fine-tuning, zero-shot scoring and `run.sh` all build models through `load_encoder(name, checkpoint)`. Names are `dnalm`, `caduceus`, `ntv2` and `random`. To add a pretrained model, write a `DnaEncoder` wrapper and add one `_LOADERS` entry, keeping Hugging Face imports lazy.

**Experiments are data (`dnalm/experiments.py`).** Each arm has a hypothesis, a prediction recorded before running, flags relative to `compare_to`, and GPU hours. Arms are compute-matched by hours (2.5 h), not steps, and change one knob. `jobs/experiment.sh` reads flags and hours from this module, so do not put scientific settings in shell scripts.

## Invariants the gates enforce

- **Exact resume.** Two same-seed runs must be identical, and stop+resume must be bit-exact with an uninterrupted run (gate 6, `tests/gate_pretrain.sh`). Trainer changes must preserve RNG-state save/restore (CPU and CUDA).
- **Reachable `--steps`.** The LR schedule is a cosine over `cfg.steps`. If `--steps` is unreachable the LR never anneals, so `--max-hours` is only a safety net. `experiment.sh` derives steps from the measured 5.62 steps/s. Interrupt with `--stop-at`, not a smaller `--steps`, when comparing trajectories.
- **Same tracks.** Both conservation tracks must be 470-way; mixing depths fails silently (`scripts/check_bigwigs.py`).
- **Run from the right clone.** Cluster jobs `cd` to `SLURM_SUBMIT_DIR` and must be submitted from the clone that has `data/`.

## No personal information or secrets

Never write personal information, private keys, credentials or anything else that could leak into any file, commit message, pull request, notebook output or published artifact. This includes names tied to accounts, email addresses, phone numbers, university/Moodle IDs, usernames, home directory paths, machine hostnames, chat content, SSH/GPG/TLS keys, API tokens (Hugging Face, Weights & Biases), passwords and `.env` contents. Use placeholders (`<user>`, `<moodle-id>`, `$HOME`) and environment variables. Check `git diff --staged` for these before every commit. Full rule: `CONTRIBUTING.md`.

## Repository conventions

- `data/`, `runs/`, `logs/`, checkpoints and `docs/` are gitignored; results summaries in `results/` are committed.
- Commits follow Conventional Commits, `type(scope): summary` (see `CONTRIBUTING.md`).
- Code comments explain why, often citing the failure they prevent (job IDs, gate letters); keep that style.
