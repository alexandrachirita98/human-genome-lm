"""The shared encoder loader: names, dispatch and trainability.

Offline: the Hugging Face wrappers are stubbed at from_pretrained, so this
checks routing, not the downloaded models (test_caduceus / test_ntv2 do that).
"""
from __future__ import annotations

import pytest
import torch.nn as nn

from dnalm.caduceus import CaduceusEncoder
from dnalm.encoders import canonical, load_encoder, parse_spec, set_trainable
from dnalm.model import DnaLM, ModelConfig
from dnalm.ntv2 import NucleotideTransformerEncoder

TINY = ModelConfig(hidden=32, layers=3, heads=2, ffn=64, max_len=64)


@pytest.mark.parametrize("name", ["dnalm", "caduceus", "ntv2", "random"])
def test_encoder_names_resolve(name):
    assert canonical(name) == name


@pytest.mark.parametrize("name", ["hyena", "ours", "public", "windows"])
def test_unknown_name_is_rejected(name):
    # ours/public/windows were the pre-registry arm names; they are gone.
    with pytest.raises(ValueError, match="unknown encoder"):
        canonical(name)


def test_spec_splits_name_from_checkpoint():
    assert parse_spec("caduceus") == ("caduceus", None)
    assert parse_spec("caduceus=org/model") == ("caduceus", "org/model")
    assert parse_spec("dnalm=runs/a/ckpt.pt") == ("dnalm", "runs/a/ckpt.pt")


def test_dnalm_roundtrip_and_window_check(tmp_path):
    ck = tmp_path / "ckpt.pt"
    DnaLM(TINY).save(ck)
    body = load_encoder("dnalm", str(ck), window=64)
    assert isinstance(body, DnaLM) and body.cfg.hidden == 32
    with pytest.raises(ValueError, match="max_len"):
        load_encoder("dnalm", str(ck), window=128)


def test_dnalm_needs_a_checkpoint():
    with pytest.raises(ValueError, match="needs a checkpoint"):
        load_encoder("dnalm")


def test_random_is_seeded():
    a = load_encoder("random", window=128, seed=3)
    b = load_encoder("random", window=128, seed=3)
    assert all((p == q).all() for p, q in zip(a.parameters(), b.parameters()))


def test_random_matches_the_main_run_encoder():
    """The random control is the main run's body before training: the
    pilot-selected 10 x 512 model at a 1,024-base window, 32.5M parameters
    (results/pilot_decision.md). Pretraining keeps a 2,048-row position table
    at that window, so a table sized to the window would be a smaller model."""
    body = load_encoder("random", window=1024, seed=1)
    assert (body.cfg.layers, body.cfg.hidden) == (10, 512)
    # params_millions() is the closed form the pilot table reports.
    assert round(body.cfg.params_millions(), 1) == 32.5


@pytest.mark.parametrize("name,cls", [("caduceus", CaduceusEncoder),
                                      ("ntv2", NucleotideTransformerEncoder)])
def test_hf_encoders_dispatch_with_default_and_explicit_id(monkeypatch, name, cls):
    seen = []
    monkeypatch.setattr(cls, "from_pretrained", classmethod(lambda c, mid: seen.append(mid) or mid))
    load_encoder(name)
    load_encoder(name, "org/other")
    assert seen == [cls.DEFAULT_ID, "org/other"]


def test_set_trainable_modes_on_dnalm():
    body = DnaLM(TINY)
    total = sum(p.numel() for p in body.parameters())
    trainable = lambda: sum(p.numel() for p in body.parameters() if p.requires_grad)

    set_trainable(body, "frozen")
    assert trainable() == 0
    set_trainable(body, "adapter")
    expected = sum(p.numel() for m in body.adapter_modules() for p in m.parameters())
    assert trainable() == expected < total
    set_trainable(body, "full")
    assert trainable() == total


def test_adapter_mode_needs_adapter_modules():
    with pytest.raises(TypeError, match="adapter_modules"):
        set_trainable(nn.Linear(2, 2), "adapter")
    with pytest.raises(ValueError, match="mode"):
        set_trainable(nn.Linear(2, 2), "lora")



def test_every_wrapper_satisfies_the_adapter_contract():
    # adapter_modules is part of DnaEncoder (interfaces.py); each wrapper must have it.
    for cls in (DnaLM, CaduceusEncoder, NucleotideTransformerEncoder):
        assert callable(getattr(cls, "adapter_modules", None)), cls.__name__
