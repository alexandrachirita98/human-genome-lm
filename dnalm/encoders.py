"""One place that turns an encoder name into a DnaEncoder.

Fine-tuning, zero-shot scoring and run.sh all load their model through
`load_encoder`, so every pretrained body is reachable from every entry point
and an arm is scored the same way wherever it runs.

    load_encoder("dnalm", "runs/exp-baseline/ckpt_last.pt")
    load_encoder("caduceus")                      # default HF checkpoint
    load_encoder("ntv2", "InstaDeepAI/nucleotide-transformer-v2-100m-multi-species")
    load_encoder("random", window=1024, seed=1)   # untrained DnaLM control

Adding a pretrained model: write a wrapper implementing DnaEncoder
(dnalm/interfaces.py), then add one entry to _LOADERS.
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from .interfaces import DnaEncoder

MODES = ("frozen", "adapter", "full")


def canonical(name: str) -> str:
    """Return `name` if it is a registered encoder; reject unknown names."""
    if name not in ENCODERS:
        known = ", ".join(ENCODERS)
        raise ValueError(f"unknown encoder {name!r}; expected one of: {known}")
    return name


def parse_spec(spec: str) -> tuple[str, str | None]:
    """'caduceus' -> ('caduceus', None); 'dnalm=runs/x/ckpt.pt' -> ('dnalm', 'runs/x/ckpt.pt')."""
    name, sep, checkpoint = spec.partition("=")
    return canonical(name), (checkpoint if sep else None)


def load_encoder(name: str, checkpoint: str | None = None, *,
                 window: int | None = None, seed: int = 0) -> DnaEncoder:
    """Build the encoder `name`.

    checkpoint: a local .pt file for 'dnalm' (required), a Hugging Face id or
        local directory for 'caduceus' / 'ntv2' (optional, defaults to the
        wrapper's DEFAULT_ID), ignored for 'random'.
    window: the sequence length the caller will feed. Checked against a DnaLM
        checkpoint's learned positions, and sets max_len for 'random'.
    """
    return _LOADERS[canonical(name)](checkpoint, window, seed)


# ── one loader per encoder; imports stay lazy so HF code loads only when used ──
def _random(checkpoint, window, seed):
    from .model import DnaLM, ModelConfig
    # The main run's untrained body. pretrain.py grows the position table to
    # the window but never shrinks it below the default, so the same rule here
    # keeps the control at the main run's 32.5M parameters, not 32.0M.
    cfg = ModelConfig()
    cfg.max_len = max(cfg.max_len, window or 0)
    torch.manual_seed(seed)
    return DnaLM(cfg)


def _dnalm(checkpoint, window, seed):
    if not checkpoint:
        raise ValueError("encoder 'dnalm' needs a checkpoint (.pt file)")
    from .model import DnaLM
    body, _ = DnaLM.load(checkpoint, strict=False)
    if window and window > body.cfg.max_len:
        raise ValueError(f"window {window} > checkpoint max_len {body.cfg.max_len}")
    return body


def _caduceus(checkpoint, window, seed):
    from .caduceus import CaduceusEncoder
    return CaduceusEncoder.from_pretrained(checkpoint or CaduceusEncoder.DEFAULT_ID)


def _ntv2(checkpoint, window, seed):
    from .ntv2 import NucleotideTransformerEncoder
    return NucleotideTransformerEncoder.from_pretrained(
        checkpoint or NucleotideTransformerEncoder.DEFAULT_ID)


_LOADERS: dict[str, Callable[[str | None, int | None, int], DnaEncoder]] = {
    "dnalm": _dnalm,
    "random": _random,
    "caduceus": _caduceus,
    "ntv2": _ntv2,
}
ENCODERS = tuple(_LOADERS)


def set_trainable(body: nn.Module, mode: str) -> None:
    """Freeze or unfreeze an encoder for stage-2 fine-tuning.

    frozen  : nothing in the body trains (linear probe on the head only)
    adapter : only the modules the encoder returns from adapter_modules()
    full    : everything trains
    """
    if mode not in MODES:
        raise ValueError(f"unknown trainability mode {mode!r}; expected one of {MODES}")
    for p in body.parameters():
        p.requires_grad = mode == "full"
    if mode == "adapter":
        if not hasattr(body, "adapter_modules"):
            raise TypeError(f"{type(body).__name__} has no adapter_modules(); "
                            f"cannot fine-tune it in 'adapter' mode")
        for module in body.adapter_modules():
            for p in module.parameters():
                p.requires_grad = True
