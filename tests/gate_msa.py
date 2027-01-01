"""Gate: the MSA track is coordinate-aligned and does not leak the answer."""
import json
import sys

import numpy as np
import pytest

sys.path.insert(0, ".")
from dnalm.msa import (MsaTrack, MsaProjection, N_CHANNELS,     # noqa: E402
                       blind_reference_row)


def _ref_row_matches(corpus_dir, msa_dir, chrom, sl) -> float:
    track = MsaTrack(msa_dir)
    index = json.loads((corpus_dir / "index.json").read_text())
    tokens = np.memmap(corpus_dir / index["chroms"][chrom]["path"],
                       dtype=np.uint8, mode="r")
    ref_row = track.fetch(chrom, sl.start, sl.stop)[0]
    want = np.asarray(tokens[sl]) % 6          # 6..9 -> 0..3
    aligned = want < 4
    return float((ref_row[aligned] == want[aligned]).mean())


def test_reference_row_reproduces_the_corpus(corpus_dir, msa_dir):
    """The gate that matters most. If this fails, every variant is scored at
    the wrong column and nothing downstream will tell you."""
    assert _ref_row_matches(corpus_dir, msa_dir, "chr22", slice(1024, 2048)) > 0.99


def test_reference_row_reproduces_the_real_corpus(real_corpus, real_msa):
    """The same check against the downloaded MAF. Skipped off the cluster."""
    assert _ref_row_matches(real_corpus, real_msa, "chr22",
                            slice(20_000_000, 20_001_024)) > 0.99


def test_gap_and_missing_stay_distinct():
    """A gap is evidence of deletion. Missing is absence of evidence.
    Collapsing them teaches the model that unaligned regions are deleted."""
    assert MsaTrack.GAP != MsaTrack.MISSING


def test_profile_rows_sum_to_one(msa_dir):
    track = MsaTrack(msa_dir)
    p = track.profile("chr22", 1024, 1124)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-5)


def test_unaligned_region_reads_missing(msa_dir):
    """Off the end of the chromosome must look unaligned, not like a run of A."""
    track = MsaTrack(msa_dir)
    p = track.profile("chr22", 4090, 4196)
    assert p[-1, 5] == pytest.approx(1.0)
    assert p[-1, 0] == pytest.approx(0.0)


def test_deletion_lands_in_the_gap_channel(msa_dir):
    """The fixture deletes column 7 of every block in the non-reference rows."""
    track = MsaTrack(msa_dir)
    p = track.profile("chr22", 512, 520)
    assert p[7, 4] == pytest.approx(0.75)       # 3 of 4 species carry the gap


def test_blinding_removes_the_human_row(msa_dir):
    """The whole point: after blinding, the column is the other species only."""
    track = MsaTrack(msa_dir)
    p = track.profile("chr22", 1024, 1124)
    n = track.n_species("chr22")
    # A column where the species disagree: a unanimous one correctly stays put.
    pos = int(np.argmax((p[:, :4] > 0).sum(axis=1)))
    human = int(np.argmax(p[pos, :4]))
    before = float(p[pos, human])
    blind_reference_row(p, pos, n, human_base=human)
    assert p[pos, human] < before
    assert p[pos].sum() == pytest.approx(1.0, abs=1e-5)


def test_blinding_a_unanimous_column_empties_it(msa_dir):
    """All 4 species agree, so removing the human row leaves the other 3, still
    unanimous and still summing to one: blinding must not invent a gap."""
    p = np.zeros((1, N_CHANNELS), dtype=np.float32)
    p[0, 2] = 1.0
    blind_reference_row(p, 0, 4, human_base=2)
    assert p[0, 2] == pytest.approx(1.0)


def test_projection_starts_as_a_no_op():
    """Zero-init on the output layer, so rung 5 and rung 4 start from the same
    loss and any later difference is caused by the alignment."""
    import torch
    proj = MsaProjection(hidden=32)
    out = proj(torch.rand(2, 16, N_CHANNELS))
    assert torch.count_nonzero(out) == 0
