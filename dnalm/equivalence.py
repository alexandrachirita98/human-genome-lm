"""Three-way verdicts for ablation arms: better, worse, or equivalent.

A significance test can only say "we did not find a difference", which is not
"there is no difference". When the interesting answer is a null, as it is for
repeat_weight, we need to say the second thing, and that needs a margin
declared before scoring.
"""
from __future__ import annotations

from typing import Literal

Verdict = Literal["better", "worse", "equivalent", "inconclusive"]


def verdict(arm_auprc: float, ref_auprc: float, margin: float,
            arm_lo: float, arm_hi: float) -> Verdict:
    """Compare one arm against its reference.

    arm_lo/arm_hi are the arm's bootstrap CI on AUPRC from evaluate(). The CI
    separates "equivalent" from "inconclusive": a tight interval inside the
    margin is evidence of sameness, a wide one spanning it is a small
    experiment.
    """
    diff = arm_auprc - ref_auprc
    half_width = (arm_hi - arm_lo) / 2

    if half_width > margin:
        # The measurement is blurrier than the effect being ruled out, so no
        # honest verdict is available at this n.
        return "inconclusive"
    if abs(diff) <= margin:
        return "equivalent"
    return "better" if diff > 0 else "worse"


def report_line(name: str, v: Verdict, diff: float, margin: float) -> str:
    phrasing = {
        "equivalent": f"equivalent within +/-{margin:.3f} AUPRC (diff {diff:+.4f})",
        "better": f"better by {diff:+.4f} AUPRC, beyond the +/-{margin:.3f} margin",
        "worse": f"worse by {diff:+.4f} AUPRC, beyond the +/-{margin:.3f} margin",
        "inconclusive": f"inconclusive: CI wider than the +/-{margin:.3f} margin",
    }
    return f"{name}: {phrasing[v]}"
