"""Hugging Face Caduceus wrapper implementing the DnaEncoder protocol."""
from __future__ import annotations

import torch
import torch.nn as nn

from .genome import MASK_TOKEN, N_TOKEN, PAD_TOKEN, VOCAB_SIZE


class CaduceusEncoder(nn.Module):
    """Adapts a Hugging Face CaduceusForMaskedLM model to DnaEncoder.

    Translates Genome's 11-token integer IDs (0..10) to Caduceus's vocabulary
    in token space via a precomputed lookup table, and projects output logits
    back onto [A, C, G, T] (indices 0..3) so zero_shot_llr and VariantClassifier
    work identically across local DnaLM checkpoints and public Caduceus models.
    """

    DEFAULT_ID = "kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16"

    def __init__(self, hf_model: nn.Module, tokenizer):
        super().__init__()
        self.hf_model = hf_model
        self.tokenizer = tokenizer
        self.hidden_size: int = int(hf_model.config.d_model)

        # Build an 11-entry lookup table: Genome token (0..10) -> Caduceus token ID.
        # Genome: 0..3 = ACGT, 4 = N, 5 = MASK, 6..9 = acgt, 10 = PAD.
        vocab = tokenizer.get_vocab()

        def _tok_id(candidates: list[str], fallback: int) -> int:
            for c in candidates:
                if c in vocab:
                    return int(vocab[c])
            return fallback

        n_id = _tok_id(["N", "n", tokenizer.unk_token or "<unk>"], 0)
        mask_id = (
            int(tokenizer.mask_token_id)
            if tokenizer.mask_token_id is not None
            else _tok_id(["[MASK]", "<mask>"], n_id)
        )
        pad_id = (
            int(tokenizer.pad_token_id)
            if tokenizer.pad_token_id is not None
            else _tok_id(["[PAD]", "<pad>"], n_id)
        )

        lut = [n_id] * VOCAB_SIZE
        base_hf_ids = []
        for i, base in enumerate("ACGT"):
            bid = _tok_id([base, base.lower()], n_id)
            lut[i] = bid          # uppercase A, C, G, T
            lut[6 + i] = bid      # soft-masked lowercase a, c, g, t
            base_hf_ids.append(bid)

        lut[N_TOKEN] = n_id
        lut[MASK_TOKEN] = mask_id
        lut[PAD_TOKEN] = pad_id

        self.register_buffer("in_lut", torch.tensor(lut, dtype=torch.long), persistent=False)
        self.register_buffer("base_ids", torch.tensor(base_hf_ids, dtype=torch.long), persistent=False)
        self.pad_hf_id = pad_id

    @classmethod
    def from_pretrained(cls, model_id: str = DEFAULT_ID, trust_remote_code: bool = True) -> "CaduceusEncoder":
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        model = AutoModelForMaskedLM.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        return cls(model, tok)

    def _map_inputs(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hf_ids = self.in_lut[tokens]
        attn_mask = (tokens != PAD_TOKEN).long()
        return hf_ids, attn_mask

    # ── DnaEncoder protocol ──────────────────────────────────────────────────
    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, L) -> (B, L, d_model) final hidden states without LM head."""
        hf_ids, attn_mask = self._map_inputs(tokens)
        backbone = getattr(self.hf_model, "caduceus", None) or getattr(self.hf_model, "backbone", None)
        if backbone is not None:
            out = backbone(input_ids=hf_ids, attention_mask=attn_mask)
            return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        out = self.hf_model(input_ids=hf_ids, attention_mask=attn_mask, output_hidden_states=True)
        return out.hidden_states[-1]

    def logits(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, L) -> (B, L, 4) logits ordered as [A, C, G, T]."""
        hf_ids, attn_mask = self._map_inputs(tokens)
        out = self.hf_model(input_ids=hf_ids, attention_mask=attn_mask)
        full_logits = out.logits if hasattr(out, "logits") else out[0]
        return full_logits.index_select(dim=-1, index=self.base_ids)

    # ── Stage 2 fine-tuning trainability control ──────────────────────────────
    def set_trainable(self, mode: str) -> None:
        if mode == "full":
            for p in self.parameters():
                p.requires_grad = True
            return

        for p in self.parameters():
            p.requires_grad = False

        if mode == "frozen":
            return

        if mode == "adapter":
            backbone = getattr(self.hf_model, "caduceus", None) or getattr(self.hf_model, "backbone", self.hf_model)
            inner = getattr(backbone, "backbone", backbone)
            layers = getattr(inner, "layers", None)
            if layers is None or len(layers) < 2:
                raise AttributeError(f"Could not locate .layers on Caduceus backbone ({type(inner)})")
            for blk in layers[-2:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for norm_attr in ("norm_f", "norm"):
                norm = getattr(inner, norm_attr, None)
                if norm is not None:
                    for p in norm.parameters():
                        p.requires_grad = True
            return

        raise ValueError(f"Unknown trainability mode: {mode!r}")