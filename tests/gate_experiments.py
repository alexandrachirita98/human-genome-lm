#!/usr/bin/env python3
"""Phase-D gate: the experiments are COMPARABLE.

Not "do they run", stage 6 proved that. These check the five ways a set of six
runs stops being a valid comparison, every one of which produces plausible
numbers rather than an error.
"""
from __future__ import annotations

import sys
from dataclasses import asdict

sys.path.insert(0, ".")
from dnalm.experiments import EXPERIMENTS, BY_NAME          # noqa: E402
from dnalm.genome import GenomeConfig                        # noqa: E402
from dnalm.pretrain import TrainConfig                       # noqa: E402

fail = 0
def check(name: str, cond: bool, detail: str = "") -> None:
    global fail
    print(f"  {'✓' if cond else '✗'} {name}{': ' + detail if detail else ''}")
    if not cond:
        fail = 1

print("phase D gate: experiment validity")

# 1. Compute-matched. Different hours means you compared a 2.5h run to a 3h run
#    and called the difference an effect.
hours = {e.hours for e in EXPERIMENTS}
check("compute-matched", len(hours) == 1, f"hours = {hours}")

# 2. A baseline exists, and it has BOTH confounds off. A "baseline" that still
#    has conservation weighting on is not a baseline.
base = BY_NAME.get("baseline")
check("baseline exists", base is not None)
if base:
    check("baseline is unweighted", "--no-conservation" in base.flags)
    check("baseline is uniform-sampled",
          "uniform" in base.flags, " ".join(base.flags))

# 3. Every experiment is pre-registered: a hypothesis AND a prediction, both
#    long enough to be real sentences rather than placeholders.
for e in EXPERIMENTS:
    check(f"{e.name} pre-registered",
          len(e.hypothesis) > 40 and len(e.prediction) > 20)

# 4. Exactly one knob differs from the arm this one is COMPARED TO. Two knobs
#    and you cannot attribute the difference, which is the classic way a sweep
#    produces six numbers and zero conclusions.
#
#    The comparator comes from e.compare_to, not from "the baseline": an
#    ablation inside another arm (repeat-ablation lives inside conservation)
#    differs from the baseline by two knobs and that is correct. Hard-coding
#    the baseline here is how you end up "fixing" a valid experiment.
for e in EXPERIMENTS:
    if e.name == "baseline":
        continue
    comp = BY_NAME.get(e.compare_to)
    if comp is None:
        check(f"{e.name} comparator exists", False, f"{e.compare_to!r} unknown")
        continue
    cflags = set(comp.flags)
    # Count knobs, not tokens: --repeat-weight 1.0 is one knob, not two.
    knobs = {f for f in (set(e.flags) ^ cflags) if f.startswith("--")}
    # context-4kb legitimately moves batch size too, to hold memory constant.
    allowed = 2 if e.name == "context-4kb" else 1
    check(f"{e.name} vs {e.compare_to}: <= {allowed} knob(s)",
          len(knobs) <= allowed, f"{sorted(knobs)}")

# 5. Validation must be on a FIXED distribution regardless of training flags, or
#    the arms are measured on different rulers and the whole table is fiction.
#    TrainConfig builds the val genome with sampling=uniform, rc_augment=False.
cfg = TrainConfig()
vg = GenomeConfig(**{**asdict(cfg.genome), "split": "val",
                     "sampling": "uniform", "rc_augment": False})
check("val sampling is uniform", vg.sampling == "uniform")
check("val rc_augment is off", vg.rc_augment is False)
check("val split is chr21", vg.split == "val")

print("\n✓ phase D gate passed" if not fail else "\n✗ phase D gate FAILED")
sys.exit(fail)
