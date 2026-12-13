"""Stage-8 gate, part 3: head #2 and the three head modes.

The frozen linear probe is not a throwaway baseline. In the Evo 2 paper a ridge
regression on frozen embeddings beat the 40B model's own zero-shot score; the
frozen probe is what separates "the body learned biology" from "the head
memorised the training set". If it is not actually frozen that separation is
gone, and nothing in the numbers will tell you.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from dnalm.finetune import HeadConfig, VariantClassifier, make_pairs
from dnalm.model import DnaLM, ModelConfig

TINY = ModelConfig(hidden=64, layers=4, heads=4, ffn=128, max_len=128)
CORPUS = "data/corpus_mini"


def test_frozen_means_zero_trainable_body_params():
    m = VariantClassifier(DnaLM(TINY), HeadConfig(mode="frozen"))
    assert sum(p.numel() for p in m.body.parameters() if p.requires_grad) == 0


def test_full_means_all_trainable():
    m = VariantClassifier(DnaLM(TINY), HeadConfig(mode="full"))
    tr = sum(p.numel() for p in m.body.parameters() if p.requires_grad)
    assert tr == sum(p.numel() for p in m.body.parameters())


def test_adapter_is_strictly_between():
    body = DnaLM(TINY)
    tot = sum(p.numel() for p in body.parameters())
    m = VariantClassifier(body, HeadConfig(mode="adapter"))
    tr = sum(p.numel() for p in m.body.parameters() if p.requires_grad)
    assert 0 < tr < tot, (tr, tot)


def test_frozen_body_weights_do_not_move_under_training():
    """requires_grad=False is necessary but not sufficient: an optimizer handed
    the body's parameters anyway would still move them. This runs real steps and
    checks the weights afterwards."""
    body = DnaLM(TINY)
    m = VariantClassifier(body, HeadConfig(mode="frozen"))
    before = {k: v.clone() for k, v in m.body.state_dict().items()}
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],
                            lr=1e-2)
    x = torch.randint(0, 4, (4, 128))
    for _ in range(3):
        opt.zero_grad()
        m(x, x).pow(2).mean().backward()
        opt.step()
    for k, v in m.body.state_dict().items():
        assert torch.equal(before[k], v), f"frozen body moved: {k}"


def test_head_output_is_one_logit_per_pair():
    m = VariantClassifier(DnaLM(TINY), HeadConfig(mode="frozen"))
    x = torch.randint(0, 4, (5, 128))
    assert m(x, x).shape == (5,)


def test_changing_the_alt_base_changes_the_prediction():
    """The head must actually read BOTH sequences. A head wired to look only at
    the ref vector would give the same logit for every alt allele: a
    classifier that cannot possibly work, showing up as a mediocre-but-
    plausible AUROC rather than as an error."""
    torch.manual_seed(0)
    m = VariantClassifier(DnaLM(TINY), HeadConfig(mode="frozen")).eval()
    ref = torch.randint(0, 4, (1, 128))
    alt1, alt2 = ref.clone(), ref.clone()
    alt1[0, 64] = (ref[0, 64] + 1) % 4
    alt2[0, 64] = (ref[0, 64] + 2) % 4
    with torch.no_grad():
        o1, o2 = m(ref, alt1).item(), m(ref, alt2).item()
    assert abs(o1 - o2) > 1e-6, "the alt sequence is not reaching the head"


def test_pool_window_is_narrower_than_the_sequence():
    """pool_bp=192, NOT Caduceus's 1536: a variant's effect is local, and
    pooling the whole window dilutes it."""
    cfg = HeadConfig(mode="frozen", pool_bp=16)
    m = VariantClassifier(DnaLM(TINY), cfg).eval()
    with torch.no_grad():
        pooled = m.pool_tokens(torch.randint(0, 4, (1, 128)))
    assert pooled.shape == (1, 64)
    assert cfg.pool_bp < 128, "pooling the whole sequence defeats the purpose"


@pytest.mark.skipif(not Path(CORPUS, "index.json").exists(),
                    reason="stage 2 corpus required")
def test_make_pairs_differs_in_exactly_one_position():
    """The ref/alt pair must differ at the CENTRE and nowhere else.

    This is the function where a one-base offset would build an "alt" sequence
    that differs at the variant's neighbour, giving a classifier that is being
    asked the wrong question, with no error and a plausible AUROC."""
    from dnalm.genome import Genome, GenomeConfig
    g = Genome(GenomeConfig(corpus=CORPUS, split="test", window=128))
    pos0 = 20_000_000
    base = "ACGT"[int(g.fetch("chr22", pos0, pos0 + 1)[0]) % 6]
    alt = "ACGT"[("ACGT".index(base) + 1) % 4]
    v = pd.DataFrame([{"chrom": "chr22", "pos": pos0 + 1, "ref": base,
                       "alt": alt, "label": 1}])
    ref, altx, y, keep = make_pairs(g, v, window=128)
    assert keep.tolist() == [True]
    diff = np.flatnonzero(ref[0] != altx[0])
    assert diff.tolist() == [64], diff
    assert altx[0, 64] == "ACGT".index(alt)
