"""Stage-4 gate: the window sampler.

Half of these tests need no data. The ones that do are marked @needs_corpus and
skip cleanly, so the no-data half still runs while a download is in flight.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dnalm.genome import (MASK_TOKEN, N_TOKEN, PAD_TOKEN, SPLIT_CHROMS,
                          VOCAB_SIZE, Genome, GenomeConfig, reverse_complement)

CORPUS = "data/corpus_mini"
needs_corpus = pytest.mark.skipif(
    not Path(CORPUS, "index.json").exists(),
    reason=f"no corpus at {CORPUS}: run ./run.sh corpus first")


# ── reverse complement: no data needed ───────────────────────────────────────
def test_rc_is_an_involution():
    """Applying it twice must be the identity, over the WHOLE vocabulary,
    including MASK, PAD and N, not just the four bases."""
    t = np.arange(VOCAB_SIZE, dtype=np.int64)
    assert reverse_complement(reverse_complement(t)).tolist() == t.tolist()


def test_rc_swaps_the_right_pairs():
    # ACGT -> (reverse) TGCA -> (complement) ACGT. A palindrome, by construction.
    assert reverse_complement(np.array([0, 1, 2, 3])).tolist() == [0, 1, 2, 3]
    # AAAA -> TTTT
    assert reverse_complement(np.array([0, 0, 0, 0])).tolist() == [3, 3, 3, 3]


def test_rc_preserves_repeat_case():
    """A reverse-complemented repeat is still a repeat. If the case is dropped
    here, half the training windows lose their repeat annotation."""
    out = reverse_complement(np.array([6, 7, 8, 9]))
    assert all(x >= 6 for x in out), out


def test_rc_fixes_n_mask_and_pad():
    """N, MASK and PAD have no complement; they must map to themselves, or the
    reverse-strand pass turns padding into real bases."""
    for tok in (N_TOKEN, MASK_TOKEN, PAD_TOKEN):
        assert reverse_complement(np.array([tok]))[0] == tok


@pytest.mark.parametrize("window", [8, 9, 256, 1024, 2048])
def test_rc_centre_index_is_not_half(window):
    """The silent scoring bug, pinned down here so the evaluator inherits the fact.

    Reversal sends index i to (window - 1 - i), so a variant at `half` does NOT
    stay at `half` for an even window. Stage 8 must read the reverse strand at
    `window - 1 - half`. Reading `half` scores the NEIGHBOURING base and
    quietly degrades every RC-averaged score without ever raising."""
    rng = np.random.default_rng(0)
    half, rc_pos = window // 2, window - 1 - (window // 2)
    for _ in range(20):
        t = rng.integers(0, 4, window)
        assert reverse_complement(t)[rc_pos] == 3 - t[half]
    if window % 2 == 0:
        assert rc_pos != half, "even windows must NOT be centre-symmetric"


def test_splits_are_disjoint_and_cover_the_genome():
    """A random split leaks genes across train/test and the model scores well by
    recognising the gene. A chromosome split is the whole defence, so it had
    better actually partition."""
    tr, va, te = (set(SPLIT_CHROMS[s]) for s in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert len(tr | va | te) == 24


# ── against the mini corpus ──────────────────────────────────────────────────
@needs_corpus
def test_sample_returns_the_promised_shapes_and_dtypes():
    """This is the GenomeSampler contract from stage 1, enforced."""
    g = Genome(GenomeConfig(corpus=CORPUS, split="test", window=256))
    t, w = g.sample(4, np.random.default_rng(0))
    assert t.shape == (4, 256) and t.dtype == np.int64
    assert w.shape == (4, 256) and w.dtype == np.float32
    assert t.min() >= 0 and t.max() < VOCAB_SIZE


@needs_corpus
def test_sample_rejects_gappy_windows():
    """max_n_frac exists so the model does not spend its budget on assembly
    gaps. chr21 and chr22 have large centromeric N blocks, so this is real."""
    g = Genome(GenomeConfig(corpus=CORPUS, split="test", window=512,
                            max_n_frac=0.05))
    t, _ = g.sample(32, np.random.default_rng(1))
    n_frac = (t == N_TOKEN).mean(axis=1)
    assert (n_frac <= 0.05).mean() > 0.9, n_frac.max()


@needs_corpus
def test_fetch_pads_off_both_ends_without_shifting():
    """A window near a chromosome start must be PAD-prefixed, not slid inward.
    Sliding would silently move the variant off centre in stage 8."""
    g = Genome(GenomeConfig(corpus=CORPUS, split="test", window=64))
    t = g.fetch("chr22", -10, 10)
    assert len(t) == 20
    assert (t[:10] == PAD_TOKEN).all()


@needs_corpus
def test_fetch_is_deterministic():
    g = Genome(GenomeConfig(corpus=CORPUS, split="test", window=64))
    a = g.fetch("chr22", 20_000_000, 20_000_064)
    b = g.fetch("chr22", 20_000_000, 20_000_064)
    assert (a == b).all()


@needs_corpus
def test_same_seed_gives_the_same_windows():
    """Sampler reproducibility is what makes the stage-6 bit-exact resume test
    possible at all."""
    cfg = dict(corpus=CORPUS, split="test", window=128, rc_augment=False)
    a = Genome(GenomeConfig(**cfg)).sample(8, np.random.default_rng(7))[0]
    b = Genome(GenomeConfig(**cfg)).sample(8, np.random.default_rng(7))[0]
    assert (a == b).all(), "same seed must give the same windows"


@needs_corpus
def test_rc_augment_flips_about_half_and_nothing_else():
    """Every augmented window must be EITHER the forward read at its locus or
    that read's exact reverse complement, never some third thing, and both
    must actually occur.

    Drawing one window per fresh generator keeps the two configurations on the
    same locus: rc_augment consumes an extra random draw per window, so a
    batched comparison would desynchronise locus selection and end up comparing
    different parts of the genome (asking for ~0.5 and measuring 0.98)."""
    cfg = dict(corpus=CORPUS, split="test", window=128)
    off_g = Genome(GenomeConfig(**cfg, rc_augment=False))
    on_g = Genome(GenomeConfig(**cfg, rc_augment=True))

    same = flipped = 0
    for i in range(100):
        f = off_g.sample(1, np.random.default_rng(1000 + i))[0][0]
        a = on_g.sample(1, np.random.default_rng(1000 + i))[0][0]
        if (a == f).all():
            same += 1
        elif (a == reverse_complement(f)).all():
            flipped += 1
        else:
            raise AssertionError(
                f"window {i} is neither the forward read nor its RC: the "
                f"augmentation is corrupting windows")
    assert 20 < flipped < 80, f"{flipped}/100 flipped, expect ~50"
    assert same + flipped == 100


@needs_corpus
def test_weights_are_mean_one_per_window():
    """Stage 3 proved this for one interval. Here it must hold for every sampled
    window, including the reverse-complemented ones, which is what catches a
    reverse that flips tokens but forgets the weights."""
    g = Genome(GenomeConfig(corpus=CORPUS, split="test", window=256))
    _, w = g.sample(8, np.random.default_rng(3))
    assert np.allclose(w.mean(axis=1), 1.0, atol=1e-2), w.mean(axis=1)
