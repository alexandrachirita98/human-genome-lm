"""Stage-8 gate, part 4: the Caduceus public-checkpoint adapter.

Follows the repo convention:
  * Deterministic offline tests run first with a lightweight stub matching the
    Hugging Face CaduceusForMaskedLM layout, so `gate_all.sh` works offline and
    on compute nodes without internet access.
  * An integration test against the real Hugging Face checkpoint runs when
    `transformers` is installed and the Hub (or local HF cache) is reachable.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from dnalm.caduceus import CaduceusEncoder
from dnalm.encoders import set_trainable
from dnalm.finetune import HeadConfig, VariantClassifier
from dnalm.genome import MASK_TOKEN, N_TOKEN, PAD_TOKEN, VOCAB_SIZE


# ── Offline stub matching CaduceusForMaskedLM structure ──────────────────────
class _DummyTokenizer:
    """Mimics Caduceus's character-level tokenizer vocabulary."""

    def __init__(self):
        # Deliberately scrambled base IDs (T=7, G=8, C=9, A=10) so a test that
        # forgets to reorder output logits onto [A, C, G, T] fails loudly.
        self._vocab = {
            "[PAD]": 0,
            "[MASK]": 1,
            "[CLS]": 2,
            "[SEP]": 3,
            "N": 4,
            "T": 7,
            "G": 8,
            "C": 9,
            "A": 10,
        }
        self.pad_token_id = 0
        self.mask_token_id = 1
        self.unk_token = "N"

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)


class _DummyBackbone(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_layers: int = 4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.layers = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_layers)])
        self.norm_f = nn.LayerNorm(d_model)

    # Same signature as the real Caduceus backbone: no attention_mask. A stub
    # that accepted one let the wrapper pass it, and the real model raised
    # TypeError on the first forward.
    def forward(self, input_ids: torch.Tensor):
        h = self.emb(input_ids)
        for layer in self.layers:
            h = F.gelu(layer(h))
        return SimpleNamespace(last_hidden_state=self.norm_f(h))


class _DummyCaduceusForMaskedLM(nn.Module):
    def __init__(self, vocab_size: int = 16, d_model: int = 32, n_layers: int = 4):
        super().__init__()
        self.config = SimpleNamespace(d_model=d_model)
        self.caduceus = SimpleNamespace(backbone=_DummyBackbone(vocab_size, d_model, n_layers))
        # Expose callable backbone matching HF CaduceusModel wrapper
        self._backbone_mod = self.caduceus.backbone
        self.caduceus = self._backbone_mod
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        output_hidden_states: bool = False,
    ):
        out = self._backbone_mod(input_ids=input_ids)
        h = out.last_hidden_state
        logits = self.lm_head(h)
        if output_hidden_states:
            return SimpleNamespace(logits=logits, hidden_states=(h,))
        return SimpleNamespace(logits=logits)


@pytest.fixture
def stub_encoder() -> CaduceusEncoder:
    torch.manual_seed(0)
    return CaduceusEncoder(_DummyCaduceusForMaskedLM(vocab_size=16, d_model=32, n_layers=4), _DummyTokenizer())


# ── Offline unit tests ───────────────────────────────────────────────────────
def test_input_lut_maps_all_genome_tokens_and_preserves_case_invariance(stub_encoder: CaduceusEncoder):
    """Genome 0..3 (ACGT) and 6..9 (acgt) must map to the exact same HF base IDs."""
    lut = stub_encoder.in_lut.tolist()
    assert len(lut) == VOCAB_SIZE
    assert lut[0:4] == [10, 9, 8, 7]     # A, C, G, T in dummy vocab
    assert lut[6:10] == [10, 9, 8, 7]    # soft-masked a, c, g, t
    assert lut[N_TOKEN] == 4
    assert lut[MASK_TOKEN] == 1
    assert lut[PAD_TOKEN] == 0


def test_embed_and_logits_conform_to_dna_encoder_protocol(stub_encoder: CaduceusEncoder):
    """embed -> (B, L, hidden_size); logits -> (B, L, 4) ordered [A, C, G, T]."""
    x = torch.randint(0, VOCAB_SIZE, (3, 64))
    emb = stub_encoder.embed(x)
    lg = stub_encoder.logits(x)
    assert emb.shape == (3, 64, stub_encoder.hidden_size)
    assert lg.shape == (3, 64, 4)


def test_logits_channel_order_matches_acgt(stub_encoder: CaduceusEncoder):
    """Verify output channel 0..3 corresponds to A, C, G, T rather than raw HF ID order."""
    x = torch.tensor([[0, 1, 2, 3]])
    with torch.no_grad():
        hf_ids = stub_encoder._map_inputs(x)
        raw_logits = stub_encoder.hf_model(input_ids=hf_ids).logits
        projected = stub_encoder.logits(x)

    # Dummy vocab put A=10, C=9, G=8, T=7
    expected = torch.stack(
        [raw_logits[..., 10], raw_logits[..., 9], raw_logits[..., 8], raw_logits[..., 7]],
        dim=-1,
    )
    assert torch.allclose(projected, expected, atol=1e-6)


def test_set_trainable_modes(stub_encoder: CaduceusEncoder):
    tot = sum(p.numel() for p in stub_encoder.parameters())

    set_trainable(stub_encoder, "frozen")
    assert sum(p.numel() for p in stub_encoder.parameters() if p.requires_grad) == 0

    set_trainable(stub_encoder, "adapter")
    tr_adapter = sum(p.numel() for p in stub_encoder.parameters() if p.requires_grad)
    assert 0 < tr_adapter < tot

    set_trainable(stub_encoder, "full")
    tr_full = sum(p.numel() for p in stub_encoder.parameters() if p.requires_grad)
    assert tr_full == tot


def test_variant_classifier_runs_with_caduceus_encoder(stub_encoder: CaduceusEncoder):
    """End-to-end forward + backward pass inside VariantClassifier."""
    clf = VariantClassifier(stub_encoder, HeadConfig(mode="adapter", pool_bp=16, hidden=32))
    ref = torch.randint(0, 10, (4, 64))
    alt = ref.clone()
    alt[:, 32] = (ref[:, 32] + 1) % 4

    out = clf(ref, alt)
    assert out.shape == (4,)
    out.pow(2).mean().backward()

    # Head and unfrozen adapter layers must receive gradients; frozen early layers must not
    head_grads = [p.grad for p in clf.head.parameters() if p.grad is not None]
    assert len(head_grads) > 0
    assert stub_encoder.hf_model.caduceus.layers[0].weight.grad is None
    assert stub_encoder.hf_model.caduceus.layers[-1].weight.grad is not None


# ── Optional live Hugging Face checkpoint integration test ────────────────────
def _can_load_hf_caduceus() -> bool:
    try:
        import mamba_ssm  # noqa: F401
        import transformers  # noqa: F401
        from huggingface_hub import HfApi

        HfApi().model_info(CaduceusEncoder.DEFAULT_ID, timeout=3.0)
        return True
    except Exception:
        return False


@pytest.mark.skipif(
    not _can_load_hf_caduceus(),
    reason="mamba_ssm/transformers not installed (Linux A100 only) or HF Hub unreachable",
)
def test_real_caduceus_ph_checkpoint_smoke():
    """Verify real Caduceus-Ph weights load and produce valid embeddings & logits."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = CaduceusEncoder.from_pretrained().to(device).eval()

    x = torch.randint(0, 10, (2, 128), device=device)
    with torch.no_grad():
        emb = enc.embed(x)
        lg = enc.logits(x)

    assert emb.shape == (2, 128, enc.hidden_size)
    assert lg.shape == (2, 128, 4)
    assert torch.isfinite(emb).all()
    assert torch.isfinite(lg).all()