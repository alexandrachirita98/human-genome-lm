#!/bin/bash
# Stage-6 gate. Four checks, ~2 minutes, no GPU.
#
#   A. 50 steps: starts at ln(4), does not collapse, no NaN, validation runs
#   B. two identical runs are IDENTICAL   <- without this, C proves nothing
#   C. interrupt + resume == straight through, BIT-EXACT
#   D. SIGTERM -> loadable checkpoint -> clean exit
#
# Check B before C is the whole trick. A resume test can only prove something
# if training is reproducible in the first place; if two fresh runs with the
# same seed already differ, a failing resume test tells you nothing about
# resume. Order the checks so each one can only fail for its own reason.
#
# WARNING: Both phases of check C pass the SAME --steps value. The LR schedule
# is a cosine over cfg.steps, so a 20-step run and a 50-step run do NOT share a
# trajectory over their first 20 steps; comparing them would fail for a reason
# that has nothing to do with resume. --stop-at interrupts without touching
# cfg.steps, which is exactly why it exists.
set -euo pipefail
cd "$(dirname "$0")/.."

CORPUS="${CORPUS:-data/corpus_mini}"
STEPS=50          # the reference run
STOP=20           # where check C interrupts it
TMP="$(mktemp -d)"
# On failure, show the log of whatever died and KEEP the directory. `set -e`
# plus a silent cleanup trap is why a resume bug in check C shows up as a bare
# "^^ FAILED" from gate_all.sh with the evidence already deleted: every run
# here redirects to a log inside $TMP, so the trap was erasing the only record
# of the error. Print the tail of the newest log, then say where the rest is.
trap 'rc=$?; if (( rc )); then
  last="$(ls -t "$TMP"/*.log 2>/dev/null | head -1)"
  [[ -n "$last" ]] && { printf "\n\033[1;31m-- tail of %s --\033[0m\n" "$last"; tail -25 "$last"; }
  printf "\n\033[1;31mgate_pretrain failed (exit %d); logs kept in %s\033[0m\n" "$rc" "$TMP"
else rm -rf "$TMP"; fi' EXIT
say() { printf '\n\033[1m── %s\033[0m\n' "$1"; }

test -f "$CORPUS/index.json" || {
  echo "no corpus at $CORPUS: do stage 2 first"; exit 1; }

say "A  $STEPS steps straight through"
./run.sh pretrain --smoke --steps "$STEPS" --corpus "$CORPUS" --out "$TMP/full" \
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
./run.sh pretrain --smoke --steps "$STEPS" --corpus "$CORPUS" --out "$TMP/again" \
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
./run.sh pretrain --smoke --steps "$STEPS" --stop-at "$STOP" \
  --corpus "$CORPUS" --out "$TMP/r" >"$TMP/r1.log" 2>&1
python - "$TMP/r/ckpt_last.pt" "$STOP" <<'PY'
import sys

import torch

ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print(f"  phase 1 stopped at step {ck['step']} (asked for {sys.argv[2]})")
assert ck["step"] == int(sys.argv[2]), "--stop-at did not stop where asked"
PY
# Resume with the SAME --steps, no --stop-at, and run to the end.
./run.sh pretrain --smoke --steps "$STEPS" --resume \
  --corpus "$CORPUS" --out "$TMP/r" >"$TMP/r2.log" 2>&1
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
    "   the global stream every step, and it is the one people forget.")

# The optimizer must match too, not just the weights. A restored model with a
# fresh Adam moment estimate diverges over the next few hundred steps:
# invisible at step 50, fatal at step 200,000.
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

say "D  SIGTERM writes a LOADABLE checkpoint"
# This is what turns a SLURM walltime kill into a resumable pause rather than a
# lost run. Wait for the loop to actually be training before signalling: under
# --smoke every step writes a checkpoint, so startup plus a few steps can take
# 20-30 s on a slow laptop, and a fixed `sleep 12` would signal a process that
# has not installed its handler yet. That looks exactly like a broken handler
# (exit 143, no checkpoint) and sends you chasing the wrong bug.
./run.sh pretrain --smoke --steps 100000 --corpus "$CORPUS" --out "$TMP/t" \
  >"$TMP/t.log" 2>&1 &
pid=$!
for _ in $(seq 60); do
  grep -q '"step"' "$TMP/t.log" 2>/dev/null && break
  kill -0 $pid 2>/dev/null || break
  sleep 1
done
kill -TERM $pid 2>/dev/null || true
wait $pid 2>/dev/null || true

# The em dash below is load-bearing: it matches the literal string printed by
# pretrain.py's signal handler. Do not "clean it up".
grep -q 'received — checkpointing' "$TMP/t.log" || {
  echo "SIGTERM not handled: a walltime kill will lose the run"
  tail -5 "$TMP/t.log"
  exit 1
}
# It must LOAD, not merely exist. os.replace is what makes the save atomic, and
# this check is what proves os.replace is actually used: a truncated file passes
# `test -f` and fails at hour 19.
python - "$TMP/t/ckpt_last.pt" <<'PY'
import sys

import torch

ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
assert {"state", "opt", "sched", "np_rng", "torch_rng"} <= set(ck)
print(f"  OK: post-SIGTERM checkpoint loads cleanly at step {ck['step']}")
PY

printf '\n\033[1;32mSTAGE 6 GATE PASSED\033[0m\n'
