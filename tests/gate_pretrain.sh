#!/bin/bash
# Pretraining gate. Five checks, ~2 minutes, no GPU.
#
#   A. 50 steps: starts at ln(4), does not collapse, no NaN, validation runs
#   B. two runs with the same seed are identical
#   C. interrupt + resume is bit-exact with running straight through
#   D. SIGTERM -> loadable checkpoint -> clean exit
#   E. a job that exhausted its --max-hours is resumed by one that advances
#
# B runs before C because a resume test proves nothing unless training is
# reproducible to begin with: if two fresh runs with the same seed already
# differ, a failing C says nothing about resume. The checks are ordered so each
# one can only fail for its own reason.
#
# Both phases of check C pass the same --steps value. The LR schedule is a
# cosine over cfg.steps, so a 20-step run and a 50-step run do not share a
# trajectory over their first 20 steps and comparing them would fail for a
# reason unrelated to resume. --stop-at interrupts without touching cfg.steps.
set -euo pipefail
cd "$(dirname "$0")/.."

CORPUS="${CORPUS:-data/corpus_mini}"
STEPS=50          # the reference run
STOP=20           # where check C interrupts it
TMP="$(mktemp -d)"
# On failure, show the log of whatever died and keep the directory. Every run
# here redirects to a log inside $TMP, so `set -e` plus a silent cleanup trap
# turned a resume bug in check C into a bare "^^ FAILED" from gate_all.sh with
# the evidence already deleted. Print the tail of the newest log, then say
# where the rest is.
trap 'rc=$?; if (( rc )); then
  last="$(ls -t "$TMP"/*.log 2>/dev/null | head -1)"
  [[ -n "$last" ]] && { printf "\n\033[1;31m-- tail of %s --\033[0m\n" "$last"; tail -25 "$last"; }
  printf "\n\033[1;31mgate_pretrain failed (exit %d); logs kept in %s\033[0m\n" "$rc" "$TMP"
else rm -rf "$TMP"; fi' EXIT
say() { printf '\n\033[1m── %s\033[0m\n' "$1"; }

test -f "$CORPUS/index.json" || {
  echo "no corpus at $CORPUS: run ./run.sh corpus first"; exit 1; }

# Conservation weights need the phyloP/phastCons bigWigs. Without them the
# checks below still exercise reproducibility, resume, signals and allocations,
# but not the weighted loss the conservation arm trains with, so the
# uniform-loss fallback is opt-in: a gate that dropped conservation silently
# would pass on a machine that cannot run the real configuration.
NOCONS=()
if [[ ! -f data/raw/phyloP.bw ]]; then
  if [[ "${GATE_ALLOW_NO_CONSERVATION:-0}" != 1 ]]; then
    echo "no data/raw/phyloP.bw: download it (RUNBOOK), or rerun with"
    echo "GATE_ALLOW_NO_CONSERVATION=1 to gate the uniform-loss arm only"
    exit 1
  fi
  echo "WARNING: GATE_ALLOW_NO_CONSERVATION=1 and no data/raw/phyloP.bw:"
  echo "         gating with --no-conservation; the weighted loss is NOT checked"
  NOCONS=(--no-conservation)
fi
pretrain() { ./run.sh pretrain --smoke "${NOCONS[@]}" --corpus "$CORPUS" "$@"; }

say "A  $STEPS steps straight through"
pretrain --steps "$STEPS" --out "$TMP/full" \
  >"$TMP/full.log" 2>&1 || { tail -30 "$TMP/full.log"; exit 1; }
grep -m1 '^device' "$TMP/full.log"
python - "$TMP/full.log" <<'PY'
import json, math, sys

recs = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
losses = [r["loss"] for r in recs if "loss" in r]
assert losses, "no loss logged at all"
print(f"  first {losses[0]:.4f}  last {losses[-1]:.4f}  (ln4 = {math.log(4):.4f})")
assert abs(losses[0] - math.log(4)) < 0.30, "does not start at ln(4)"
assert all(l == l for l in losses), "NaN in the loss"
assert losses[-1] > 0.9, "ALERT: loss collapsed, the %6 target bug?"
val = [r for r in recs if "val_loss" in r]
assert val, "validation never ran, check val_every against --steps"
print(f"  validation ran {len(val)}x, last val_loss {val[-1]['val_loss']:.4f}")
PY

say "B  training must be REPRODUCIBLE before resume can be tested"
pretrain --steps "$STEPS" --out "$TMP/again" \
  >"$TMP/again.log" 2>&1
python - "$TMP/full" "$TMP/again" <<'PY'
import sys

import torch

a = torch.load(f"{sys.argv[1]}/ckpt_last.pt", map_location="cpu",
               weights_only=False)
b = torch.load(f"{sys.argv[2]}/ckpt_last.pt", map_location="cpu",
               weights_only=False)
worst = max((v.float() - b["state"][k].float()).abs().max().item()
            for k, v in a["state"].items())
print(f"  two fresh runs, same seed: max weight difference {worst:.2e}")
assert worst < 1e-6, (
    "FAIL: training is NOT reproducible, so no resume test can be bit-exact.\n"
    "   Cause: weight init and dropout draw from torch's GLOBAL RNG, not from\n"
    "   self.trng. Trainer.__init__ must call torch.manual_seed(cfg.seed)\n"
    "   BEFORE constructing the model.")
print("  OK: same seed gives the same model")
PY

say "C  interrupt + resume must be BIT-EXACT"
pretrain --steps "$STEPS" --stop-at "$STOP" --out "$TMP/r" >"$TMP/r1.log" 2>&1
cp "$TMP/r/run.json" "$TMP/r1.run.json"
python - "$TMP/r/ckpt_last.pt" "$STOP" <<'PY'
import sys

import torch

ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print(f"  phase 1 stopped at step {ck['step']} (asked for {sys.argv[2]})")
assert ck["step"] == int(sys.argv[2]), "--stop-at did not stop where asked"
PY
# Resume with the same --steps, no --stop-at, and run to the end.
pretrain --steps "$STEPS" --resume --out "$TMP/r" >"$TMP/r2.log" 2>&1
grep -m1 'resumed from' "$TMP/r2.log" || { echo "did not resume!"; exit 1; }
python - "$TMP/full" "$TMP/r" <<'PY'
import sys

import torch

a = torch.load(f"{sys.argv[1]}/ckpt_last.pt", map_location="cpu",
               weights_only=False)
b = torch.load(f"{sys.argv[2]}/ckpt_last.pt", map_location="cpu",
               weights_only=False)
assert a["step"] == b["step"], (a["step"], b["step"])

worst, name = 0.0, ""
for k, v in a["state"].items():
    d = (v.float() - b["state"][k].float()).abs().max().item()
    if d > worst:
        worst, name = d, k
print(f"  max weight difference {worst:.2e}  (worst: {name or 'none'})")
assert worst < 1e-5, (
    "FAIL: resume is NOT bit-exact. Check that np_rng, torch_rng AND the\n"
    "   global torch RNG state are all saved and restored: dropout draws from\n"
    "   the global stream every step.")

# The optimizer must match too, not just the weights. A restored model with a
# fresh Adam moment estimate diverges over the next few hundred steps: not
# visible at step 50, but fatal at step 200,000.
sa, sb = a["opt"]["state"], b["opt"]["state"]
assert sa.keys() == sb.keys(), "optimizer state has different parameter sets"
moments = [(sa[k][m] - sb[k][m]).abs().max().item()
           for k in sa for m in ("exp_avg", "exp_avg_sq") if m in sa[k]]
print(f"  max optimizer-moment difference {max(moments):.2e}")
assert max(moments) < 1e-5, "FAIL: optimizer state is not being restored"

assert a["sched"]["last_epoch"] == b["sched"]["last_epoch"], \
    "FAIL: scheduler not restored, the LR will jump on every requeue"
print("  OK: weights, optimizer moments and scheduler all match")
PY
# The run record must tell the pause from the completion, and keep one run.
python - "$TMP/r1.run.json" "$TMP/r/run.json" "$STOP" "$STEPS" <<'PY'
import json, sys

paused, done = (json.load(open(p)) for p in sys.argv[1:3])
stop, steps = int(sys.argv[3]), int(sys.argv[4])
assert (paused["status"], paused["step"]) == ("paused", stop), paused
assert (done["status"], done["step"]) == ("complete", steps), done
assert done["final_checkpoint"] == "ckpt_final.pt", done
assert done["run_id"] == paused["run_id"], "resume started a different run"
print(f"  OK: run.json paused at {stop}, complete at {steps}, same run id")
PY

say "D  SIGTERM writes a LOADABLE checkpoint"
# This is what turns a SLURM walltime kill into a resumable pause rather than a
# lost run. Wait for the loop to be training before signalling: under --smoke
# every step writes a checkpoint, so startup plus a few steps can take 20-30 s
# on a slow laptop, and a fixed `sleep 12` would signal a process that has not
# installed its handler yet. That presents as a broken handler (exit 143, no
# checkpoint) and points at the wrong bug.
#
# Calls ./run.sh directly rather than the pretrain() helper: a backgrounded
# shell function runs in a bash subshell, so $! is that subshell and the SIGTERM
# never reaches Python, which is the failure this check exists to catch.
./run.sh pretrain --smoke "${NOCONS[@]}" --corpus "$CORPUS" --steps 100000 \
  --out "$TMP/t" >"$TMP/t.log" 2>&1 &
pid=$!
for _ in $(seq 60); do
  grep -q '"step"' "$TMP/t.log" 2>/dev/null && break
  kill -0 $pid 2>/dev/null || break
  sleep 1
done
kill -TERM $pid 2>/dev/null || true
wait $pid 2>/dev/null || true

# The em dash below matches the literal string pretrain.py's signal handler
# prints; it is matched, not decorative.
grep -q 'received — checkpointing' "$TMP/t.log" || {
  echo "SIGTERM not handled: a walltime kill will lose the run"
  tail -5 "$TMP/t.log"
  exit 1
}
# The checkpoint must load, not merely exist: a truncated file passes `test -f`
# and fails at hour 19. os.replace is what makes the save atomic, and this is
# the check that it is actually used.
python - "$TMP/t/ckpt_last.pt" "$TMP/t/run.json" <<'PY'
import json, sys

import torch

ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
assert {"state", "opt", "sched", "np_rng", "torch_rng"} <= set(ck)
print(f"  OK: post-SIGTERM checkpoint loads cleanly at step {ck['step']}")
rec = json.load(open(sys.argv[2]))
assert (rec["status"], rec["step"]) == ("paused", ck["step"]), rec
print("  OK: run.json records the SIGTERM as a pause")
PY

say "E  a new allocation gets its OWN --max-hours"
# Job 1 runs out its allowance and pauses. Job 2 resumes the same run with the
# same allowance and must train on rather than pause at once: --max-hours guards
# this job's walltime, while the run's cumulative hours carry over in the
# checkpoint. Checking the walltime against the cumulative clock made every
# replacement job stop after a single step.
#
# 0.0075 h is 27 s. It was 0.001 h (3.6 s), which a slow CPU spends almost
# entirely on startup: job 1 then pauses at step 1 and job 2 cannot clear a
# fixed step threshold, so the check failed on machine speed rather than on the
# clock it is testing. The budget has to be long enough that the steps after
# startup dominate it.
ALLOW=(--steps 100000 --max-hours 0.0075)
pretrain "${ALLOW[@]}" --out "$TMP/a" >"$TMP/a1.log" 2>&1
grep -q '\[walltime\]' "$TMP/a1.log" || { echo "job 1 did not hit its allowance"; exit 1; }
first=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["step"])' "$TMP/a/run.json")
pretrain "${ALLOW[@]}" --resume --out "$TMP/a" >"$TMP/a2.log" 2>&1
grep -m1 "at step $first " "$TMP/a2.log" || { echo "job 2 did not report step $first"; exit 1; }
python - "$TMP/a/run.json" "$first" <<'PY'
import json, sys

rec, first = json.load(open(sys.argv[1])), int(sys.argv[2])
print(f"  job 1 paused at step {first}, job 2 at step {rec['step']} "
      f"({rec['train_hours'] * 3600:.1f} s of training in total)")
assert rec["status"] == "paused", rec
# Job 2 gets the same wall-clock budget as job 1, so it should cover a similar
# number of steps. Half of job 1's is the slack for a cold page cache on the
# resume. Comparing against job 1 rather than a fixed count keeps the check on
# the clock instead of on how fast this particular machine trains.
gained = rec["step"] - first
assert gained >= max(2, first // 2), (
    f"FAIL: the replacement job advanced {gained} steps against job 1's "
    f"{first}.\n   --max-hours must be measured from this process's start, "
    f"not from the run's first step.")
PY

printf '\n\033[1;32mPRETRAIN GATE PASSED\033[0m\n'
