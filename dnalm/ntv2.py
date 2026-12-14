"""Nucleotide Transformer v2 (NTv2) adapter conforming to the DnaEncoder protocol."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


def _ensure_transformers_esm_compat() -> None:
    """Restore transformers<5 helpers/attributes required by InstaDeep NTv2 remote code."""
    import transformers.pytorch_utils as pu
    from transformers.modeling_utils import PreTrainedModel

    if not hasattr(pu, "find_pruneable_heads_and_indices"):
        def find_pruneable_heads_and_indices(
            heads: list[int],
            n_heads: int,
            head_size: int,
            already_pruned_heads: set[int],
        ) -> tuple[set[int], torch.LongTensor]:
            mask = torch.ones(n_heads, head_size)
            heads = set(heads) - already_pruned_heads
            for head in heads:
                head -= sum(1 if h < head else 0 for h in already_pruned_heads)
                mask[head] = 0
            mask = mask.view(-1).contiguous().eq(1)
            index: torch.LongTensor = torch.arange(len(mask))[mask].long()
            return heads, index

        pu.find_pruneable_heads_and_indices = find_pruneable_heads_and_indices

    if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
        def _get_all_tied_weights_keys(self) -> dict[str, str]:
            if "all_tied_weights_keys" in self.__dict__:
                return self.__dict__["all_tied_weights_keys"]
            tied = getattr(self, "_tied_weights_keys", None) or []
            if isinstance(tied, dict):
                return tied
            target = "esm.embeddings.word_embeddings.weight"
            return {k: target for k in tied}

        def _set_all_tied_weights_keys(self, value: dict[str, str]) -> None:
            self.__dict__["all_tied_weights_keys"] = value

        PreTrainedModel.all_tied_weights_keys = property(
            _get_all_tied_weights_keys, _set_all_tied_weights_keys
        )

    if not hasattr(PreTrainedModel, "get_extended_attention_mask"):
        def get_extended_attention_mask(
            self,
            attention_mask: torch.Tensor,
            input_shape: tuple[int, ...],
            device: torch.device | None = None,
            dtype: torch.dtype | None = None,
        ) -> torch.Tensor:
            if dtype is None:
                dtype = self.dtype
            if attention_mask.dim() == 3:
                extended_attention_mask = attention_mask[:, None, :, :]
            elif attention_mask.dim() == 2:
                extended_attention_mask = attention_mask[:, None, None, :]
            else:
                raise ValueError(
                    f"Wrong shape for attention_mask (shape {attention_mask.shape})"
                )
            extended_attention_mask = extended_attention_mask.to(dtype=dtype)
            extended_attention_mask = (1.0 - extended_attention_mask) * torch.finfo(dtype).min
            return extended_attention_mask

        PreTrainedModel.get_extended_attention_mask = get_extended_attention_mask

    if not hasattr(PreTrainedModel, "get_head_mask"):
        def get_head_mask(
            self,
            head_mask: torch.Tensor | None,
            num_hidden_layers: int,
            is_attention_chunked: bool = False,
        ) -> list[torch.Tensor | None]:
            if head_mask is not None:
                if head_mask.dim() == 1:
                    head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
                    head_mask = head_mask.expand(num_hidden_layers, -1, -1, -1, -1)
                elif head_mask.dim() == 2:
                    head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
                if is_attention_chunked:
                    head_mask = head_mask.unsqueeze(-1)
                return head_mask.to(dtype=self.dtype)
            return [None] * num_hidden_layers

        PreTrainedModel.get_head_mask = get_head_mask


@dataclass
class NTv2Config:
    d_model: int = 512
    max_len: int = 12288


class NucleotideTransformerEncoder(nn.Module):
    """Wraps InstaDeepAI Nucleotide Transformer v2 to expose base-level (B, L, D)
    embeddings and (B, L, 4) A/C/G/T logits matching DnaLM's interface.
    """

    DEFAULT_ID = "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        d_model: int | None = None,
        max_len: int | None = None,
    ):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer

        cfg_obj = getattr(model, "config", None)
        if d_model is None:
            d_model = getattr(cfg_obj, "hidden_size", 512)
        if max_len is None:
            max_toks = getattr(cfg_obj, "max_position_embeddings", 2050) - 2
            max_len = max(1024, max_toks * 6)
        self.cfg = NTv2Config(d_model=d_model, max_len=max_len)

        vocab = tokenizer.get_vocab()
        id_to_tok = {idx: tok for tok, idx in vocab.items()}
        vocab_size = max(id_to_tok.keys()) + 1

        base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
        tok_bases = torch.full((vocab_size, 6), 4, dtype=torch.long)
        tok_lens = torch.zeros(vocab_size, dtype=torch.long)
        single_base_ids = [-1, -1, -1, -1]

        for tid, tok in id_to_tok.items():
            clean = tok.replace("▁", "").strip().upper()
            if clean in base_map and len(clean) == 1:
                single_base_ids[base_map[clean]] = tid
            if 1 <= len(clean) <= 6 and all(ch in "ACGTN" for ch in clean):
                tok_lens[tid] = len(clean)
                for j, ch in enumerate(clean):
                    tok_bases[tid, j] = base_map.get(ch, 4)

        self.register_buffer("_tok_bases", tok_bases, persistent=False)
        self.register_buffer("_tok_lens", tok_lens, persistent=False)
        self.register_buffer("_single_base_ids", torch.tensor(single_base_ids, dtype=torch.long), persistent=False)
        self.register_buffer(
            "_ascii_lut",
            torch.tensor([65, 67, 71, 84, 78, 78, 65, 67, 71, 84, 78], dtype=torch.uint8),
            persistent=False,
        )
        self._cls_id: int = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 0
        self._pad_id: int = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1

    @property
    def hidden_size(self) -> int:
        return self.cfg.d_model

    @property
    def layers(self) -> nn.ModuleList:
        """Expose underlying transformer blocks so adapter/layer-freezing logic works uniformly."""
        if hasattr(self.model, "layers"):
            return self.model.layers
        base = getattr(self.model, "esm", self.model)
        if hasattr(base, "encoder") and hasattr(base.encoder, "layer"):
            return base.encoder.layer
        raise AttributeError("Underlying NTv2 model has no encoder.layer or layers module list")

    def adapter_modules(self) -> list[nn.Module]:
        """What 'adapter' fine-tuning unfreezes: the last transformer block."""
        return [self.layers[-1]]

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = DEFAULT_ID,
        trust_remote_code: bool = True,
    ) -> "NucleotideTransformerEncoder":
        _ensure_transformers_esm_compat()
        from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer

        config = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        if not hasattr(config, "is_decoder"):
            config.is_decoder = False
        if not hasattr(config, "add_cross_attention"):
            config.add_cross_attention = False

        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        model = AutoModelForMaskedLM.from_pretrained(
            model_id,
            config=config,
            trust_remote_code=trust_remote_code,
        )
        return cls(model=model, tokenizer=tokenizer)

    def _tokens_to_strings(self, tokens: torch.Tensor) -> list[str]:
        """Convert (B, L) integer genome tokens (0..10) into uppercase DNA strings."""
        ascii_bytes = self._ascii_lut[tokens.clamp(0, 10)].cpu().numpy()
        return [row.tobytes().decode("ascii") for row in ascii_bytes]

    def _tokenize_batch(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seqs = self._tokens_to_strings(tokens)
        enc = self.tokenizer(
            seqs,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        device = tokens.device
        return enc["input_ids"].to(device, non_blocking=True), enc["attention_mask"].to(device, non_blocking=True)

    def _forward_hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Run transformer trunk directly (skipping the 4107-way MLM head when only embeddings are needed)."""
        base = getattr(self.model, "esm", None)
        if callable(base):
            out = base(input_ids=input_ids, attention_mask=attention_mask)
            return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        if hasattr(outputs, "hidden_states") and outputs.hidden_states is not None:
            return outputs.hidden_states[-1]
        return outputs[0]

    def _expand_slice_to_bases(
        self,
        seq_tensor: torch.Tensor,
        input_ids: torch.Tensor,
        target_len: int,
        start_bp: int = 0,
        end_bp: int | None = None,
    ) -> torch.Tensor:
        """Vectorized expansion of (B, T, C) k-mer features to base slice [start_bp:end_bp]."""
        B, T, C = seq_tensor.shape
        device = seq_tensor.device
        if end_bp is None:
            end_bp = target_len
        slice_len = end_bp - start_bp

        lengths = self._tok_lens[input_ids]  # (B, T)
        cum_ends = torch.cumsum(lengths, dim=1)  # (B, T)
        base_pos = (
            torch.arange(start_bp, end_bp, device=device)
            .unsqueeze(0)
            .expand(B, slice_len)
            .contiguous()
        )
        tok_idx = torch.searchsorted(cum_ends, base_pos, right=True).clamp(max=T - 1)

        valid = base_pos < cum_ends[:, -1:].clamp(max=target_len)
        gather_idx = tok_idx.unsqueeze(-1).expand(B, slice_len, C)
        out = torch.gather(seq_tensor, dim=1, index=gather_idx)
        return out * valid.unsqueeze(-1).to(out.dtype)

    def _expand_to_bases(
        self,
        seq_tensor: torch.Tensor,
        input_ids: torch.Tensor,
        target_len: int,
    ) -> torch.Tensor:
        return self._expand_slice_to_bases(seq_tensor, input_ids, target_len, 0, target_len)

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return base-level hidden representations of shape (B, L, d_model)."""
        _, L = tokens.shape
        input_ids, attention_mask = self._tokenize_batch(tokens)
        hidden = self._forward_hidden(input_ids, attention_mask)
        return self._expand_slice_to_bases(hidden, input_ids, L, 0, L)

    # Rows x tokens^2 that one forward pass may attend over. A 1,024-base window
    # is ~171 6-mer tokens, but the tokenizer spells every N (and any 6-mer
    # holding one) letter by letter, so a window near an assembly gap grows to
    # ~1,000 tokens and padding drags the whole batch with it. Job 327550 asked
    # for 39 GiB of attention scores on a 2,048-row batch padded to ~800 tokens.
    # Ordinary batches stay under this budget and run in one pass, as before.
    attn_budget: int = 2048 * 256 * 256

    def embed_pool_center(self, tokens: torch.Tensor, pool_bp: int) -> torch.Tensor:
        """Return mean-pooled representation over the centered `pool_bp` window directly."""
        _, L = tokens.shape
        c, half = L // 2, pool_bp // 2
        s, e = max(0, c - half), min(L, c + half)
        input_ids, attention_mask = self._tokenize_batch(tokens)
        B, T = input_ids.shape
        if B * T * T <= self.attn_budget:
            hidden = self._forward_hidden(input_ids, attention_mask)
            return self._expand_slice_to_bases(hidden, input_ids, L, s, e).mean(dim=1)

        # Longest rows first, each chunk trimmed to its own longest row (the
        # tokenizer pads on the right), so long rows cost memory only where
        # they occur and short rows keep large chunks.
        lens = attention_mask.sum(dim=1)
        order = torch.argsort(lens, descending=True)
        parts, rows = [], []
        i = 0
        while i < B:
            t = int(lens[order[i]])
            idx = order[i:i + max(1, self.attn_budget // (t * t))]
            ids, mask = input_ids[idx, :t], attention_mask[idx, :t]
            hidden = self._forward_hidden(ids, mask)
            parts.append(self._expand_slice_to_bases(hidden, ids, L, s, e).mean(dim=1))
            rows.append(idx)
            i += len(idx)
        pooled = torch.cat(parts)
        out = torch.empty_like(pooled)
        out[torch.cat(rows)] = pooled
        return out

    def logits(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return per-position A/C/G/T logits of shape (B, L, 4)."""
        B, L = tokens.shape
        input_ids, attention_mask = self._tokenize_batch(tokens)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        mlm_logits = outputs.logits

        T = mlm_logits.shape[1]
        base_logits_tok = torch.full(
            (B, T, 6, 4), float("-inf"), dtype=mlm_logits.dtype, device=mlm_logits.device
        )
        valid_mask = self._tok_lens > 0
        valid_ids = torch.nonzero(valid_mask, as_tuple=True)[0]
        if valid_ids.numel() > 0:
            v_logits = mlm_logits[:, :, valid_ids]
            v_bases = self._tok_bases[valid_ids]
            for j in range(6):
                for c in range(4):
                    sel = v_bases[:, j] == c
                    if sel.any():
                        base_logits_tok[:, :, j, c] = torch.logsumexp(v_logits[:, :, sel], dim=-1)

        out = torch.zeros((B, L, 4), dtype=mlm_logits.dtype, device=mlm_logits.device)
        lengths = self._tok_lens[input_ids]
        for b in range(B):
            pos = 0
            for t in range(T):
                k = int(lengths[b, t].item())
                if k <= 0:
                    continue
                take = min(k, L - pos)
                if take > 0:
                    out[b, pos : pos + take] = base_logits_tok[b, t, :take]
                pos += take
                if pos >= L:
                    break
        return out

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.logits(tokens)