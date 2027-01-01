"""Gate: the stack fits on val only and reports honest coefficients."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from dnalm.stack import fit_stack, apply_stack, coefficients, feature_frame  # noqa: E402


def _synthetic(n=4000, seed=0):
    """phyloP carries real signal; `noise` carries none. The stack must notice."""
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 2, n)
    return pd.DataFrame({"label": label,
                         "phylop": label * 2.0 + rng.normal(0, 1.0, n),
                         "noise": rng.normal(0, 1.0, n)})


def test_useless_feature_gets_near_zero_weight():
    pipe = fit_stack(_synthetic(), features=("phylop", "noise"))
    co = coefficients(pipe, features=("phylop", "noise"))
    assert abs(co["noise"]) < 0.15, co
    assert co["phylop"] > 1.0, co


def test_refuses_a_tiny_fit_set():
    try:
        fit_stack(_synthetic(n=50), features=("phylop", "noise"))
    except ValueError:
        return
    raise AssertionError("fit_stack accepted 50 rows")


def test_apply_propagates_nan_rather_than_imputing():
    df = _synthetic()
    pipe = fit_stack(df, features=("phylop", "noise"))
    test = df.head(10).copy()
    test.loc[test.index[0], "phylop"] = np.nan
    s = apply_stack(pipe, test, features=("phylop", "noise"))
    assert np.isnan(s[0]) and np.isfinite(s[1:]).all()


def test_feature_frame_aligns_positionally():
    """A sliced frame keeps its original index labels; the score arrays do not.
    Joining on the label would silently misalign every row."""
    df = _synthetic(n=200).iloc[100:]
    out = feature_frame(df, np.arange(100.0), np.arange(100.0) * 2)
    assert out.llr.to_numpy()[0] == 0.0 and out.phylop.to_numpy()[3] == 6.0
    assert len(out) == 100


def test_feature_frame_rejects_a_length_mismatch():
    try:
        feature_frame(_synthetic(n=10), np.zeros(9), np.zeros(10))
    except ValueError:
        return
    raise AssertionError("feature_frame accepted mismatched lengths")
