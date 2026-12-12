"""Stage-1 gate: the contracts exist and say what we agreed they say.

These tests have no implementations behind them yet. They fail loudly if
someone renames a frozen column or drops a protocol method, which is the one
kind of drift that is expensive to discover late.
"""
from __future__ import annotations

import typing

import pytest

from dnalm import interfaces as I


def test_genome_sampler_has_both_methods():
    assert hasattr(I.GenomeSampler, "sample")
    assert hasattr(I.GenomeSampler, "fetch")


def test_encoder_exposes_embed_and_logits():
    """The body's public API is two calls. If a third appears, stage 8 has
    probably started reaching into internals."""
    public = {n for n in dir(I.DnaEncoder) if not n.startswith("_")}
    assert {"embed", "logits"} <= public


def test_variant_row_columns_are_frozen():
    """Downstream code indexes these by name. Renaming one is a breaking change
    that must be a deliberate, visible edit, hence this test."""
    assert set(typing.get_type_hints(I.VariantRow)) == {
        "chrom", "pos", "ref", "alt", "label", "consequence", "gene", "split",
        "source", "review_stars"}


def test_metrics_row_carries_pos_rate_and_both_cis():
    """pos_rate travels with every AUPRC forever. It is part of the contract,
    not a nicety: an AUPRC of 0.18 is state of the art when positives are rare,
    so the number alone is not a result."""
    h = set(typing.get_type_hints(I.MetricsRow))
    assert "pos_rate" in h
    assert {"auroc_lo", "auroc_hi", "auprc_lo", "auprc_hi"} <= h


def test_evaluate_is_not_implemented_yet():
    """Stage 8 replaces this. Until then it must raise, not silently return
    something plausible."""
    with pytest.raises(NotImplementedError):
        I.evaluate(None, None)
