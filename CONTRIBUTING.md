# Contributing

How a change gets into `human-genome-lm`, and the rules every change follows.
Setup and how to run each stage are in [RUNBOOK.md](RUNBOOK.md).

## Workflow

1. Obtain push access to the repository, or fork it.
2. Branch from an up-to-date `main`. Name the branch `<type>/<short-topic>`,
   for example `feat/shared-encoder-loader` or `fix/rng-resume`.
3. Make one focused change per branch. Split unrelated fixes into their own
   branches.
4. Run the checks below and make sure they pass.
5. Open a pull request into `main`. Describe what changed, why, and how it was
   tested. Link the result file or run directory if the change affects
   training or scores.
6. Obtain one approving review from another contributor before merging. Do not push
   directly to `main`.

## Checks before a pull request

```bash
source .venv/bin/activate
OMP_NUM_THREADS=2 python -m pytest -q
./run.sh gates
python -m pip check
```

- All unit tests pass. Tests whose data or checkpoints are absent may
  skip; they must not fail.
- All eight stage gates pass. Changes to the corpus, sampler, model,
  pretraining or resume logic also run the gates against the real corpus on
  the cluster: `CORPUS=data/corpus ./tests/gate_all.sh`.
- A change to training code runs the smoke pretraining from the runbook to a
  finite loss.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <summary in imperative mood>

Optional body: why the change was needed, and anything a reviewer must know.
```

- Types: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `chore`, `exp`
  (experiment runs and their results).
- Scope is the area touched: `train`, `encoders`, `score`, `corpus`,
  `variants`, `jobs`, `scripts`, `notebooks`.
- Keep the summary under 72 characters. Example:
  `perf(train): avoid per-step GPU synchronization`.

## Code rules

- **One entry point.** New stages get a `./run.sh` command. SLURM scripts call
  `run.sh` or `python -m dnalm.<module>`, never a copy of the logic.
- **Experiments are data.** Define a new experiment as an entry in
  `dnalm/experiments.py`, with a hypothesis and a prediction written before
  the run. Do not put scientific settings in shell scripts.
- **Compute-matched comparisons.** Every experiment arm gets the same GPU
  hours as the arm it is compared to, and changes one knob relative to it.
- **New pretrained models** go through the encoder registry: implement the
  `DnaEncoder` protocol from `dnalm/interfaces.py`, add one entry to
  `_LOADERS` in `dnalm/encoders.py`, and add a test next to
  `tests/test_encoders.py`. Keep Hugging Face imports lazy inside the loader.
- **Interfaces are contracts.** Changing a protocol or typed dict in
  `dnalm/interfaces.py` means updating every implementation and its tests in
  the same pull request.
- **Tests with code.** New modules and bug fixes come with unit tests. A bug
  fix includes a test that failed before the fix.
- **Resume must stay exact.** Changes to the trainer must keep a stopped and
  resumed run bit-identical to an uninterrupted one. Gate 6 checks this.
- **Keep `exec` in `run.sh`** for long-running commands, so SLURM's SIGTERM
  reaches Python and a walltime kill becomes a clean pause.
- **Comments explain why.** Write a comment when the reason for the code is
  not obvious from the code itself, such as a past failure it prevents.

## Data, checkpoints and results

- Never commit genome files, bigWigs, parquet tables, checkpoints, logs or
  `runs/`. `.gitignore` already excludes them; do not force-add them.
- Data must be reproducible from a script in `scripts/`. A new dataset comes
  with its download or build script and, if it is new to the project, a
  notebook in `notebooks/` that describes it.
- Commit result summaries (`results/*.json`, `results/*.md`, plots) together
  with the commit hash and job ID that produced them.
## No personal information or secrets

Nothing that identifies a person or grants access goes into the repository:
not in code, comments, docs, notebooks (including their saved outputs),
results, logs, commit messages or pull request text.

- **Personal information:** names tied to accounts, email addresses, phone
  numbers, university or Moodle IDs, usernames, home directory paths
  (`/home/<user>/...`), hostnames of personal machines, chat excerpts.
- **Secrets:** private keys (SSH, GPG, TLS), API tokens, Hugging Face and
  Weights & Biases keys, passwords, `.env` files, cookies, session tokens,
  cluster credentials, `~/.ssh/config` contents.
- **Leak paths:** stack traces, `wandb` or SLURM logs, notebook cell outputs
  and screenshots that show any of the above.

Use placeholders such as `<user>`, `<moodle-id>` or `$HOME`, and read
credentials from environment variables that are never committed. Before every
commit, review `git diff --staged` for any of the above. If something leaks,
rotate the credential immediately: removing it in a later commit does not
remove it from git history.

## Cluster etiquette

- Never build environments or run training on the fep front end; use `srun`
  or `sbatch`.
- Run `./tests/gate_all.sh` before requesting a GPU.
- Keep `--time` close to what the job needs, and cancel jobs that are no longer
  needed with `scancel`.

## Reporting problems

Open a GitHub issue with:

- the exact command that was run,
- the expected result and the actual result, with the full error,
- the environment (local machine or cluster node, GPU, `git rev-parse --short HEAD`).
