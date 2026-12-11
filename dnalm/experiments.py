#!/usr/bin/env python3
"""The six delta-step experiments, as data rather than as shell history.

One entry per experiment: a name, a hypothesis, the flags that differ from the
baseline, and what we predicted BEFORE running it. The prediction field is the
one people skip and the one the course grades: a project that predicts its own
null results and then confirms them is stronger than one surprised at the end.

    python -m dnalm.experiments list
    python -m dnalm.experiments flags conservation
    python -m dnalm.experiments table
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field, asdict


@dataclass
class Experiment:
    name: str
    hypothesis: str
    prediction: str
    flags: list[str] = field(default_factory=list)
    # Hours of GPU. Deliberately uniform: compute-matched arms or no comparison.
    hours: float = 2.5
    # Which arm this one is read against. Almost always the baseline, but an
    # ablation WITHIN another arm must name that arm instead, or the "one knob"
    # rule below is measured against the wrong thing. Gate D enforces this.
    compare_to: str = "baseline"


# 🔴 Every experiment is compute-matched to the baseline by HOURS, not by steps.
# A config that is slower per step gets fewer steps, which is the honest
# comparison: we are asking "what is the best use of 2.5 GPU-hours", not "what
# is the best use of 50,200 steps" (73,000 at this document's predicted
# throughput; ~50,200 at the 5.58 steps/s measured on this node).
EXPERIMENTS = [
    Experiment(
        name="baseline",
        hypothesis="Uniform sampling, uniform loss. The floor every other arm "
                   "is measured against.",
        prediction="val loss settles 1.05-1.20 at 2.5h. Not 0.95: that needs 24h.",
        flags=["--no-conservation", "--sampling", "uniform"],
    ),
    Experiment(
        name="conservation",
        hypothesis="Conserved positions carry the disease signal and repeats "
                   "waste capacity, so weighting the loss by phyloP/phastCons "
                   "with 10x repeat down-weighting should improve zero-shot "
                   "variant scoring even though it HURTS raw val loss.",
        prediction="val loss WORSE than baseline by 0.02-0.08 (it is optimising "
                   "a different objective). Zero-shot AUPRC better by 0.01-0.04. "
                   "If val loss improves, suspect the mean-normalisation.",
        flags=["--sampling", "uniform"],
    ),
    Experiment(
        name="repeat-ablation",
        hypothesis="GPN-Star inherited repeat_weight=0.1 from its predecessor "
                   "WITHOUT EVER ABLATING IT. Setting it to 1.0 keeps the "
                   "conservation weighting and removes only the repeat "
                   "down-weighting, which isolates a constant nobody has tested.",
        prediction="Genuinely unknown, which is why this is the experiment worth "
                   "running. If 1.0 matches 0.1, a cited constant is doing nothing.",
        flags=["--sampling", "uniform", "--repeat-weight", "1.0"],
        # 🔴 Read against `conservation`, NOT the baseline: this is an ablation
        # inside the conservation arm. Against the baseline it would differ by
        # two knobs and attribute the repeat effect to the weighting itself.
        compare_to="conservation",
    ),
    Experiment(
        name="conserved-windows",
        hypothesis="Training on the top 5% most-conserved windows plus a small "
                   "random sample concentrates compute where the signal is. The "
                   "biggest data-budget lever in the GPN-Star recipe.",
        prediction="Best zero-shot of the six. Val loss on chr21 is NOT "
                   "comparable to the others: different training distribution.",
        flags=["--sampling", "conserved"],
    ),
    Experiment(
        name="no-rc",
        hypothesis="DNA reads the same on both strands, so reverse-complement "
                   "augmentation should act as a free 2x on data.",
        prediction="Slightly worse than baseline, 0.01-0.03 val loss. Small, "
                   "because 2.5h sees the genome less than once and augmentation "
                   "pays off on the second pass.",
        flags=["--no-conservation", "--sampling", "uniform", "--no-rc-augment"],
    ),
    Experiment(
        name="context-4kb",
        hypothesis="Longer context gives the model more to condition on.",
        prediction="SMALL OR NULL, predicted in advance. GPN-MSA wins the whole "
                   "TraitGym benchmark at 128 bp, so context is demonstrably not "
                   "the bottleneck. At equal compute, 4x window means 4x smaller "
                   "batch, so this may well be worse.",
        flags=["--no-conservation", "--sampling", "uniform",
               "--window", "4096", "--batch-size", "8"],
    ),
]

BY_NAME = {e.name: e for e in EXPERIMENTS}


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"

    if cmd == "list":
        for e in EXPERIMENTS:
            print(f"{e.name:<20} {e.hours}h   {' '.join(e.flags)}")

    elif cmd == "flags":
        name = sys.argv[2]
        if name not in BY_NAME:
            raise SystemExit(f"unknown experiment {name!r}; "
                             f"have {list(BY_NAME)}")
        print(" ".join(BY_NAME[name].flags))      # consumed by jobs/experiment.sh

    elif cmd == "hours":
        print(BY_NAME[sys.argv[2]].hours)

    elif cmd == "table":
        # The pre-registration table. Print it, paste it into the report, and
        # do not edit it after the runs land.
        print("| experiment | hypothesis | prediction (pre-registered) |")
        print("| :-- | :-- | :-- |")
        for e in EXPERIMENTS:
            print(f"| `{e.name}` | {e.hypothesis} | {e.prediction} |")

    elif cmd == "json":
        print(json.dumps([asdict(e) for e in EXPERIMENTS], indent=2))

    else:
        raise SystemExit(f"usage: python -m dnalm.experiments "
                         f"[list|flags NAME|hours NAME|table|json]")


if __name__ == "__main__":
    main()
