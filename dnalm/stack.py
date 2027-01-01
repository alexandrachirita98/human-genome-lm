"""Logistic stack over the model's LLR and phyloP.

phyloP says a POSITION is under selection and never looks at which letter the
patient has, so a pathogenic and a benign change at the same conserved base get
the same score. Our LLR does look at the allele. Combining the two measures what
the model ADDS to conservation, which is why it is reported alongside each rung
and never instead of it. The convention follows GPN-MSA (Benegas et al. 2025,
Nat Biotechnol 43:1960-1965), which reports its model both alone and stacked.

Fit on chr21 (val), applied to chr22 (test). Fitting on test would report the
regression's ability to memorise 32k variants, not the model's.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ("llr", "phylop")


def fit_stack(val: pd.DataFrame, features=FEATURES):
    """Standardised before fitting: phyloP spans about -20..+10 and our LLR
    spans single digits, so an unscaled fit makes the two coefficients
    incomparable, which is the only thing we wanted to read off them."""
    X = val.loc[:, list(features)].to_numpy(dtype=float)
    y = val["label"].to_numpy(dtype=int)
    ok = np.isfinite(X).all(axis=1)
    if ok.sum() < 100:
        raise ValueError(f"only {ok.sum()} complete val rows; refusing to fit")
    pipe = make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=1000, C=1.0))
    pipe.fit(X[ok], y[ok])
    return pipe


def apply_stack(pipe, test: pd.DataFrame, features=FEATURES) -> np.ndarray:
    """P(pathogenic) on test. NaN where a feature is missing, so evaluate()
    drops the row instead of scoring it as a confident 0.5."""
    X = test.loc[:, list(features)].to_numpy(dtype=float)
    out = np.full(len(test), np.nan)
    ok = np.isfinite(X).all(axis=1)
    out[ok] = pipe.predict_proba(X[ok])[:, 1]
    return out


def coefficients(pipe, features=FEATURES) -> dict[str, float]:
    """Standardised coefficients. A near-zero llr coefficient is the result
    'our model adds nothing to conservation', which is reportable."""
    lr = pipe.named_steps["logisticregression"]
    return dict(zip(features, (float(c) for c in lr.coef_[0])))


def feature_frame(variants: pd.DataFrame, llr: np.ndarray,
                  phylop: np.ndarray) -> pd.DataFrame:
    """The two-column feature matrix, aligned positionally with `variants`.

    Positional, not by index label: callers pass sliced frames whose labels are
    no longer 0..n-1, and the score arrays come back in row order.
    """
    if not (len(variants) == len(llr) == len(phylop)):
        raise ValueError(f"length mismatch: {len(variants)} variants, "
                         f"{len(llr)} llr, {len(phylop)} phylop")
    return variants.reset_index(drop=True).assign(
        llr=np.asarray(llr, dtype=float), phylop=np.asarray(phylop, dtype=float))
