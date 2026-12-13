"""Stage-5 gate: the body, head #1, masking and the weighted loss.

No data required: run this on a train while the bigWigs download. These tests
catch the bugs that are invisible in a loss curve, which is most of the
interesting ones.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from dnalm.genome import MASK_TOKEN, N_TOKEN, PAD_TOKEN, VOCAB_SIZE
from dnalm.model import DnaLM, ModelConfig, mask_tokens, weighted_mlm_loss

TINY = ModelConfig(hidden=64, layers=2, heads=4, ffn=128, max_len=128)


# ── masking ──────────────────────────────────────────────────────────────────
def test_targets_are_bases_not_cases():
    """The `% 6` line. A soft-masked `a` (id 6) must have target A (0).

    Get this wrong and the model is asked to predict repeat-ness, which it can
    read straight off the input: the loss drops beautifully and the model learns
    nothing. If your stage-6 loss goes well below 0.9 in the first hour, this is
    the first thing to re-check."""
    tokens = torch.full((4, 64), 6)                     # all lowercase 'a'
    g = torch.Generator().manual_seed(0)
    _, targets = mask_tokens(tokens, g, p=1.0)
    assert set(targets.unique().tolist()) <= {0}, targets.unique()


def test_all_four_lowercase_map_to_their_base():
    tokens = torch.tensor([[6, 7, 8, 9] * 16])
    g = torch.Generator().manual_seed(0)
    _, targets = mask_tokens(tokens, g, p=1.0)
    assert targets[0, :4].tolist() == [0, 1, 2, 3]


def test_never_targets_n_or_pad():
    """There is no right answer at an assembly gap or past a chromosome end."""
    tokens = torch.tensor([[N_TOKEN] * 32 + [PAD_TOKEN] * 32])
    g = torch.Generator().manual_seed(0)
    _, targets = mask_tokens(tokens, g, p=1.0)
    assert (targets == -100).all()


def test_masking_rate_is_about_right():
    tokens = torch.randint(0, 4, (32, 512))
    g = torch.Generator().manual_seed(0)
    _, targets = mask_tokens(tokens, g, p=0.15)
    rate = (targets != -100).float().mean().item()
    assert 0.12 < rate < 0.18, rate


def test_eighty_ten_ten_split_is_roughly_right():
    """80% MASK / 10% random base / 10% unchanged, as in BERT. The 10%
    unchanged is what stops the model only ever attending to MASK positions, so
    its absence is a real (and invisible) regression."""
    tokens = torch.randint(0, 4, (64, 512))
    g = torch.Generator().manual_seed(0)
    inputs, targets = mask_tokens(tokens, g, p=0.15)
    chosen = targets != -100
    frac_masked = (inputs[chosen] == MASK_TOKEN).float().mean().item()
    assert 0.75 < frac_masked < 0.85, frac_masked
    unchanged = (inputs[chosen] == tokens[chosen]).float().mean().item()
    assert 0.05 < unchanged < 0.20, unchanged


def test_unmasked_positions_are_untouched():
    tokens = torch.randint(0, 4, (8, 256))
    g = torch.Generator().manual_seed(0)
    inputs, targets = mask_tokens(tokens, g, p=0.15)
    keep = targets == -100
    assert (inputs[keep] == tokens[keep]).all()


# ── the weighted loss ────────────────────────────────────────────────────────
def test_untrained_loss_is_ln4():
    """1.386 is random guessing among four letters. An untrained model must sit
    there. A different starting value means the init or the head is wrong, and
    that is not something to train through."""
    torch.manual_seed(0)
    m = DnaLM(TINY)
    g = torch.Generator().manual_seed(0)
    inputs, targets = mask_tokens(torch.randint(0, 4, (8, 128)), g)
    loss = weighted_mlm_loss(m.logits(inputs), targets).item()
    assert abs(loss - np.log(4)) < 0.25, f"{loss} vs ln4={np.log(4):.3f}"


def test_uniform_weights_equal_unweighted():
    """Weights of exactly 1.0 must be a no-op. This is what makes the
    conservation A/B a clean comparison rather than two different losses."""
    torch.manual_seed(0)
    logits, targets = torch.randn(4, 32, 4), torch.randint(0, 4, (4, 32))
    a = weighted_mlm_loss(logits, targets, None).item()
    b = weighted_mlm_loss(logits, targets, torch.ones(4, 32)).item()
    assert abs(a - b) < 1e-5, (a, b)


def test_scaling_all_weights_leaves_the_loss_unchanged():
    """A weighted MEAN, not a weighted sum. Doubling every weight must not
    double the loss, or the effective learning rate changes with the weighting
    scheme and ln(4) stops meaning "random guessing"."""
    torch.manual_seed(0)
    logits, targets = torch.randn(4, 32, 4), torch.randint(0, 4, (4, 32))
    w = torch.rand(4, 32) + 0.5
    a = weighted_mlm_loss(logits, targets, w).item()
    b = weighted_mlm_loss(logits, targets, w * 7.0).item()
    assert abs(a - b) < 1e-5, (a, b)


def test_weighted_loss_emphasises_high_weight_positions():
    logits = torch.zeros(1, 2, 4)
    logits[0, 0, 0] = 10.0          # position 0: confident and CORRECT
    logits[0, 1, 1] = 10.0          # position 1: confident and WRONG
    targets = torch.tensor([[0, 0]])
    low = weighted_mlm_loss(logits, targets, torch.tensor([[10.0, 0.1]])).item()
    high = weighted_mlm_loss(logits, targets, torch.tensor([[0.1, 10.0]])).item()
    assert high > low, (high, low)


def test_all_ignored_returns_zero_and_still_backprops():
    """A batch with nothing to score must return 0 without NaN and without
    detaching the graph, or one unlucky batch kills the run."""
    logits = torch.randn(2, 8, 4, requires_grad=True)
    loss = weighted_mlm_loss(logits, torch.full((2, 8), -100))
    assert loss.item() == 0.0 and not torch.isnan(loss)
    loss.backward()


# ── plumbing ─────────────────────────────────────────────────────────────────
def test_embed_and_logits_shapes():
    """The DnaEncoder contract from stage 1."""
    m = DnaLM(TINY)
    x = torch.randint(0, 4, (3, 128))
    assert m.embed(x).shape == (3, 128, 64)
    assert m.logits(x).shape == (3, 128, 4)


def test_head_predicts_four_bases_not_eleven():
    """Head #1 outputs 4 logits, never vocab_size. Predicting 11 would ask the
    model to predict MASK and PAD, which have no right answer."""
    assert DnaLM(TINY).logits(torch.randint(0, 4, (1, 128))).shape[-1] == 4


def test_too_long_sequence_raises_rather_than_corrupting():
    m = DnaLM(ModelConfig(hidden=32, layers=1, heads=2, ffn=64, max_len=64))
    with pytest.raises(ValueError, match="max_len"):
        m.embed(torch.randint(0, 4, (1, 128)))


def test_padding_does_not_leak_into_real_positions():
    """src_key_padding_mask must actually mask.

    The test is pad-length invariance: 64 real bases alone, versus the same 64
    followed by 64 PAD tokens. If padding is masked the real region's
    embeddings are bit-identical; if it is not, they differ by ~2.7 on this
    tiny model, so the check is decisive rather than marginal.

    Why it matters: stage 4's fetch() pads every window that runs off a
    chromosome end, and stage 8 pads every variant near one. Unmasked padding
    makes those embeddings depend on how much padding they happened to get."""
    torch.manual_seed(0)
    m = DnaLM(TINY).eval()
    real = torch.randint(0, 4, (1, 64))
    padded = torch.cat(
        [real, torch.full((1, 64), PAD_TOKEN, dtype=torch.long)], dim=1)

    with torch.no_grad():
        h_bare, h_padded = m.embed(real), m.embed(padded)
    assert torch.allclose(h_bare, h_padded[:, :64], atol=1e-5), \
        "real positions are attending to PAD: check src_key_padding_mask"


def test_param_count_formula_matches_reality():
    """The pilot's size sweep budgets off params_millions(), so a wrong formula
    plans the wrong model."""
    cfg = ModelConfig(hidden=256, layers=4, heads=4, ffn=1024, max_len=512)
    real = sum(p.numel() for p in DnaLM(cfg).parameters()) / 1e6
    assert abs(real - cfg.params_millions()) / real < 0.10, \
        (real, cfg.params_millions())


def test_save_load_roundtrip_is_exact(tmp_path):
    m = DnaLM(TINY).eval()
    x = torch.randint(0, 4, (2, 128))
    before = m.logits(x)
    m.save(tmp_path / "c.pt", step=7)
    m2, ck = DnaLM.load(tmp_path / "c.pt")
    m2.eval()
    assert ck["step"] == 7
    assert torch.allclose(before, m2.logits(x), atol=1e-5)


def test_loaded_config_round_trips(tmp_path):
    """Stage 8 loads checkpoints with strict=False. If cfg does not round-trip,
    the three arms get silently different architectures and the comparison is
    void."""
    cfg = ModelConfig(hidden=128, layers=3, heads=4, ffn=256, max_len=256)
    DnaLM(cfg).save(tmp_path / "c.pt")
    m2, _ = DnaLM.load(tmp_path / "c.pt")
    assert m2.cfg == cfg


def test_vocab_constants_agree_between_script_and_package():
    """build_corpus.py runs without the package installed, so the alphabet
    lives in two places, and must match."""
    import sys
    sys.path.insert(0, "scripts")
    import build_corpus as bc
    assert (bc.VOCAB_SIZE, bc.MASK, bc.PAD) == (VOCAB_SIZE, MASK_TOKEN, PAD_TOKEN)


def test_padded_false_matches_masked_path_when_there_is_no_padding():
    """padded=False skips the padding mask so attention can use the flash
    kernel. On a batch with no PAD it must give the same answer as the masked
    path; it is a speed switch, not a different model."""
    torch.manual_seed(0)
    m = DnaLM(TINY).eval()
    x = torch.randint(0, 4, (2, 128))
    with torch.no_grad():
        assert torch.allclose(m.embed(x, padded=True), m.embed(x, padded=False),
                              atol=1e-5)
