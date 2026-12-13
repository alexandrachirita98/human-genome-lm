"""The shared encoder loader: names, aliases, dispatch and trainability.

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


@pytest.mark.parametrize("alias,name", [("ours", "dnalm"), ("public", "caduceus"),
                                        ("windows", "ntv2"), ("random", "random")])
def test_old_arm_names_resolve(alias, name):
    assert canonical(alias) == name


def test_unknown_name_is_rejected():
    with pytest.raises(ValueError, match="unknown encoder"):
        canonical("hyena")


def test_spec_splits_name_from_checkpoint_and_resolves_aliases():
    assert parse_spec("caduceus") == ("caduceus", None)
    assert parse_spec("public=org/model") == ("caduceus", "org/model")
    assert parse_spec("dnalm=runs/a/ckpt.pt") == ("dnalm", "runs/a/ckpt.pt")


def test_dnalm_roundtrip_and_window_check(tmp_path):
    ck = tmp_path / "ckpt.pt"
    DnaLM(TINY).save(ck)
    body = load_encoder("ours", str(ck), window=64)
    assert isinstance(body, DnaLM) and body.cfg.hidden == 32
    with pytest.raises(ValueError, match="max_len"):
        load_encoder("dnalm", str(ck), window=128)


def test_dnalm_needs_a_checkpoint():
    with pytest.raises(ValueError, match="needs a checkpoint"):
        load_encoder("dnalm")


def test_random_is_seeded():
    a = load_encoder("random", window=128, seed=3)
    b = load_encoder("random", window=128, seed=3)
    assert a.cfg.max_len == 128
    assert all((p == q).all() for p, q in zip(a.parameters(), b.parameters()))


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



def test_registry_and_aliases_agree():
    from dnalm.encoders import ALIASES, ENCODERS
    assert set(ALIASES.values()) <= set(ENCODERS)
    assert not set(ALIASES) & set(ENCODERS)


def test_every_wrapper_satisfies_the_adapter_contract():
    # adapter_modules is part of DnaEncoder (interfaces.py); each wrapper must have it.
    for cls in (DnaLM, CaduceusEncoder, NucleotideTransformerEncoder):
        assert callable(getattr(cls, "adapter_modules", None)), cls.__name__
