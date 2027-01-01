"""Gate: the three-way verdict is honest about which of the three it is."""
import sys

sys.path.insert(0, ".")
from dnalm.equivalence import verdict                    # noqa: E402


def test_tight_and_close_is_equivalent():
    assert verdict(0.300, 0.305, margin=0.01, arm_lo=0.295, arm_hi=0.305) == "equivalent"


def test_tight_and_far_is_worse():
    assert verdict(0.280, 0.305, margin=0.01, arm_lo=0.275, arm_hi=0.285) == "worse"


def test_tight_and_far_is_better():
    assert verdict(0.330, 0.305, margin=0.01, arm_lo=0.325, arm_hi=0.335) == "better"


def test_wide_ci_is_never_equivalent():
    """A tiny experiment makes everything look the same. A CI wider than the
    margin cannot support an equivalence claim."""
    assert verdict(0.300, 0.305, margin=0.01, arm_lo=0.200, arm_hi=0.400) == "inconclusive"


def test_every_arm_with_a_null_prediction_declares_a_margin():
    """An arm whose prediction says 'might be no difference' needs a margin, or
    the null it is set up to find cannot be reported."""
    from dnalm.experiments import EXPERIMENTS
    for e in EXPERIMENTS:
        if "match" in e.prediction.lower() or "nothing" in e.prediction.lower():
            assert e.equivalence_margin is not None, \
                f"{e.name} can return a null with no margin"


def test_margins_are_above_our_measurement_noise():
    """The main run's bootstrap CI half-width on this test set is 0.0069. A
    margin under that makes every verdict inconclusive by construction."""
    from dnalm.experiments import EXPERIMENTS
    for e in EXPERIMENTS:
        if e.equivalence_margin is not None:
            assert e.equivalence_margin >= 0.0069, e.name
