"""Stage-8 gate, part 1: the metrics harness, tested WITHOUT a model.

Synthetic scores with known answers. If a perfect separator does not come back
as AUROC 1.0, every number this harness ever prints is suspect, so prove the
ruler before measuring anything with it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dnalm.evaluate import evaluate, format_table


def frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "chrom": "chr22", "pos": np.arange(1, n + 1), "ref": "A", "alt": "G",
        "label": rng.integers(0, 2, n), "split": "test", "source": "clinvar",
        "review_stars": 2,
        "consequence": rng.choice(["missense", "intronic", "synonymous"], n),
    })


def all_row(rows):
    return next(r for r in rows if r["stratum"] == "all")


def test_perfect_separator_is_auroc_one():
    df = frame()
    rows = evaluate(df.label.to_numpy().astype(float), df, n_boot=50)
    assert all_row(rows)["auroc"] == pytest.approx(1.0)


def test_inverted_separator_is_auroc_zero():
    """Catches a sign error in the score. The LLR is negated on purpose so that
    HIGHER means more pathogenic; lose that negation and AUROC lands near 0,
    which reads as 'the model is terrible' rather than 'the sign is flipped'.
    The fix is one character, so it is worth a test."""
    df = frame()
    rows = evaluate(1.0 - df.label.to_numpy(), df, n_boot=50)
    assert all_row(rows)["auroc"] == pytest.approx(0.0)


def test_random_scores_are_about_half():
    df = frame()
    rows = evaluate(np.random.default_rng(1).random(len(df)), df, n_boot=50)
    assert 0.40 < all_row(rows)["auroc"] < 0.60


def test_pos_rate_is_on_every_row():
    """IMPORTANT: An AUPRC without its pos_rate is not a result."""
    df = frame()
    rows = evaluate(np.random.default_rng(0).random(len(df)), df, n_boot=20)
    assert all("pos_rate" in r for r in rows)
    assert all(np.isfinite(r["pos_rate"]) for r in rows)


def test_auprc_of_random_scores_approaches_pos_rate():
    """The baseline AUPRC IS the positive rate, which is exactly why the two
    must be printed side by side."""
    df = frame(n=2000)
    rows = evaluate(np.random.default_rng(2).random(len(df)), df, n_boot=20)
    r = all_row(rows)
    assert abs(r["auprc"] - r["pos_rate"]) < 0.06, (r["auprc"], r["pos_rate"])


def test_strata_are_reported_separately_plus_all():
    df = frame()
    rows = evaluate(np.random.default_rng(0).random(len(df)), df, n_boot=20)
    strata = {r["stratum"] for r in rows}
    assert "all" in strata
    assert {"missense", "intronic", "synonymous"} <= strata


def test_cis_bracket_the_point_estimate():
    df = frame(n=800)
    rows = evaluate(np.random.default_rng(3).random(len(df)), df, n_boot=200)
    for r in rows:
        if r.get("note") or not np.isfinite(r["auroc"]):
            continue
        assert r["auroc_lo"] <= r["auroc"] <= r["auroc_hi"], r


def test_nan_scores_are_dropped_not_propagated():
    """zero_shot_llr returns NaN on a reference mismatch. Those rows must leave
    the table, not turn every metric into NaN."""
    df = frame()
    s = df.label.to_numpy().astype(float)
    s[:50] = np.nan
    r = all_row(evaluate(s, df, n_boot=20))
    assert r["n"] == len(df) - 50
    assert np.isfinite(r["auroc"])


def test_tiny_stratum_is_flagged_not_fabricated():
    """A 5-variant stratum must come back annotated, not with a confident 0.80
    AUROC that ends up in a paper."""
    df = frame(n=200)
    df.loc[df.index[:5], "consequence"] = "splice"
    df.loc[df.index[5:], "consequence"] = "missense"
    rows = evaluate(np.random.default_rng(0).random(len(df)), df, n_boot=20)
    sp = next(r for r in rows if r["stratum"] == "splice")
    assert sp.get("note") or not np.isfinite(sp["auroc"])


def test_single_class_stratum_does_not_crash():
    df = frame(n=200)
    df.loc[df.consequence == "intronic", "label"] = 1
    rows = evaluate(np.random.default_rng(0).random(len(df)), df, n_boot=20)
    assert any(r["stratum"] == "intronic" for r in rows)


def test_format_table_prints_every_row_and_the_pos_rate_header():
    df = frame()
    rows = evaluate(np.random.default_rng(0).random(len(df)), df, n_boot=20)
    out = format_table(rows)
    for r in rows:
        assert r["stratum"] in out
    assert "pos_rate" in out
