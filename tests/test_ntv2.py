"""Stage-8 gate, part 4: the Nucleotide Transformer v2 public-checkpoint adapter."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from dnalm.encoders import set_trainable
from dnalm.finetune import HeadConfig, VariantClassifier
from dnalm.genome import MASK_TOKEN, PAD_TOKEN, VOCAB_SIZE
from dnalm.ntv2 import NucleotideTransformerEncoder


class _DummyNTv2Tokenizer:
    """Mimics NTv2's 6-mer tokenizer with <cls>, <pad>, <mask>."""

    def __init__(self):
        self.cls_token_id = 0
        self.pad_token_id = 1
        self.mask_token_id = 2
        self.model_max_length = 512
        self._id_to_tok = {
            0: "<cls>",
            1: "<pad>",
            2: "<mask>",
            3: "ACGTAC",
            4: "GTACGT",
            5: "CCGTAC",
            6: "GCGTAC",
            7: "TCGTAC",
            8: "N",
        }
        self._vocab = {v: k for k, v in self._id_to_tok.items()}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def convert_ids_to_tokens(self, tid: int) -> str:
        return self._id_to_tok.get(tid, "N")

    def __call__(self, seqs: list[str], return_tensors="pt", padding=True, truncation=True, max_length=512):
        batch_ids = []
        for s in seqs:
            ids = [self.cls_token_id]
            for i in range(0, len(s), 6):
                chunk = s[i : i + 6]
                ids.append(self._vocab.get(chunk, 8))
            batch_ids.append(ids)
        max_len = max(len(x) for x in batch_ids)
        padded = [x + [self.pad_token_id] * (max_len - len(x)) for x in batch_ids]
        mask = [[1] * len(x) + [0] * (max_len - len(x)) for x in batch_ids]
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }


class _DummyNTv2Model(nn.Module):
    def __init__(self, vocab_size: int = 16, hidden_size: int = 32, n_layers: int = 4):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        emb = nn.Embedding(vocab_size, hidden_size, padding_idx=1)
        layers = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(n_layers)])
        norm = nn.LayerNorm(hidden_size)
        self.esm = SimpleNamespace(
            embeddings=emb,
            encoder=SimpleNamespace(layer=layers),
            emb_layer_norm_after=norm,
        )
        # Register submodules so .parameters() / .to(device) work
        self.emb = emb
        self.layers = layers
        self.norm = norm
        self.lm_head = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, output_hidden_states: bool = False):
        h = self.emb(input_ids)
        for layer in self.layers:
            h = torch.nn.functional.gelu(layer(h))
        h = self.norm(h)
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, hidden_states=(h,))


@pytest.fixture
def stub_ntv2() -> NucleotideTransformerEncoder:
    torch.manual_seed(0)
    return NucleotideTransformerEncoder(_DummyNTv2Model(), _DummyNTv2Tokenizer())


def test_embed_expands_6mers_back_to_exact_base_length(stub_ntv2: NucleotideTransformerEncoder):
    x = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]])  # 12 bases -> two 6-mers
    emb = stub_ntv2.embed(x)
    assert emb.shape == (1, 12, stub_ntv2.hidden_size)
    # Bases 0..5 share the first 6-mer's hidden vector; bases 6..11 share the second
    assert torch.allclose(emb[0, 0], emb[0, 5])
    assert torch.allclose(emb[0, 6], emb[0, 11])
    assert not torch.allclose(emb[0, 0], emb[0, 6])


def test_logits_scores_masked_position_across_acgt(stub_ntv2: NucleotideTransformerEncoder):
    # "ACGTAC" with base 0 masked -> tests candidates ACGTAC (3), CCGTAC (5), GCGTAC (6), TCGTAC (7)
    x = torch.tensor([[MASK_TOKEN, 1, 2, 3, 0, 1]])
    lg = stub_ntv2.logits(x)
    assert lg.shape == (1, 6, 4)
    assert torch.isfinite(lg[0, 0]).all()


def test_set_trainable_modes(stub_ntv2: NucleotideTransformerEncoder):
    tot = sum(p.numel() for p in stub_ntv2.parameters())

    set_trainable(stub_ntv2, "frozen")
    assert sum(p.numel() for p in stub_ntv2.parameters() if p.requires_grad) == 0

    set_trainable(stub_ntv2, "adapter")
    tr_adapter = sum(p.numel() for p in stub_ntv2.parameters() if p.requires_grad)
    assert 0 < tr_adapter < tot

    set_trainable(stub_ntv2, "full")
    assert sum(p.numel() for p in stub_ntv2.parameters() if p.requires_grad) == tot


def test_variant_classifier_runs_with_ntv2(stub_ntv2: NucleotideTransformerEncoder):
    clf = VariantClassifier(stub_ntv2, HeadConfig(mode="adapter", pool_bp=6, hidden=32))
    ref = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]])
    alt = ref.clone()
    alt[0, 6] = 1
    out = clf(ref, alt)
    assert out.shape == (1,)
    out.pow(2).mean().backward()
    assert stub_ntv2.layers[0].weight.grad is None
    assert stub_ntv2.layers[-1].weight.grad is not None


class _GapTokenizer(_DummyNTv2Tokenizer):
    """Spells a 6-mer holding N letter by letter, as the real NTv2 vocabulary does."""

    def __call__(self, seqs, **kw):
        batch_ids = []
        for s in seqs:
            ids = [self.cls_token_id]
            for i in range(0, len(s), 6):
                chunk = s[i : i + 6]
                ids += [8] * len(chunk) if "N" in chunk else [self._vocab.get(chunk, 8)]
            batch_ids.append(ids)
        max_len = max(len(x) for x in batch_ids)
        return {
            "input_ids": torch.tensor([x + [1] * (max_len - len(x)) for x in batch_ids]),
            "attention_mask": torch.tensor([[1] * len(x) + [0] * (max_len - len(x)) for x in batch_ids]),
        }


def test_pool_center_splits_gap_batches_without_changing_results():
    """Job 327550: rows near N runs tokenize letter by letter and padded the
    whole batch past GPU memory. Chunking must give the unchunked answer."""
    torch.manual_seed(0)
    enc = NucleotideTransformerEncoder(_DummyNTv2Model(), _GapTokenizer())
    acgt = torch.tensor([0, 1, 2, 3, 0, 1] * 4)
    rows = [acgt.clone() for _ in range(6)]
    rows[1][:12] = 4          # N run: 12 single-letter tokens
    rows[4][6:] = 4           # longest row
    x = torch.stack(rows)

    whole = enc.embed_pool_center(x, pool_bp=12)
    enc.attn_budget = 2 * 10 * 10       # forces several chunks
    forward, widths = enc._forward_hidden, []
    enc._forward_hidden = lambda ids, mask: (widths.append(ids.shape), forward(ids, mask))[1]
    chunked = enc.embed_pool_center(x, pool_bp=12)

    assert len(widths) > 1 and all(b * t * t <= enc.attn_budget or b == 1 for b, t in widths)
    assert chunked.shape == (6, enc.hidden_size)
    assert torch.allclose(whole, chunked, atol=1e-6)


def _can_load_hf_ntv2() -> bool:
    try:
        import transformers  # noqa: F401
        from huggingface_hub import HfApi

        HfApi().model_info(NucleotideTransformerEncoder.DEFAULT_ID, timeout=3.0)
        return True
    except Exception:
        return False


@pytest.mark.skipif(
    not _can_load_hf_ntv2(),
    reason="transformers not installed or Hugging Face Hub unreachable offline",
)
def test_real_ntv2_50m_checkpoint_smoke():
    """Verify real Nucleotide Transformer v2 50M weights load and run on Windows/Linux."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = NucleotideTransformerEncoder.from_pretrained().to(device).eval()

    x = torch.randint(0, 4, (2, 120), device=device)
    x_masked = x.clone()
    x_masked[:, 60] = MASK_TOKEN

    with torch.no_grad():
        emb = enc.embed(x)
        lg = enc.logits(x_masked)

    assert emb.shape == (2, 120, enc.hidden_size)
    assert lg.shape == (2, 120, 4)
    assert torch.isfinite(emb).all()
    assert torch.isfinite(lg[:, 60]).all()