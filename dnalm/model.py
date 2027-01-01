"""The body (encoder) + head #1 (MLM). Implements DnaEncoder.

Sizes come from GPN-Star's 25M config: hidden 512, FFN 2048,
8 heads x 64, 8-12 blocks. A pilot run on the cluster picks the final depth.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .genome import VOCAB_SIZE, MASK_TOKEN, PAD_TOKEN, N_TOKEN
from .msa import MsaProjection

N_BASES = 4     # head #1 only ever predicts A C G T


@dataclass
class ModelConfig:
    vocab_size: int = VOCAB_SIZE
    hidden: int = 512
    layers: int = 10
    heads: int = 8
    ffn: int = 2048
    max_len: int = 2048
    dropout: float = 0.1
    # The MSA column profile as an extra input (rung 5). False for every
    # sequence-only arm, which is every other rung of the ladder.
    msa_input: bool = False

    def params_millions(self) -> float:
        """Closed-form parameter count, for the pilot's size sweep."""
        per_layer = 4 * self.hidden ** 2 + 2 * self.hidden * self.ffn
        return (self.vocab_size * self.hidden        # embeddings (tiny! 11 rows)
                + self.max_len * self.hidden         # learned positions
                + self.layers * per_layer
                + self.hidden * N_BASES) / 1e6


class DnaLM(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        c = self.cfg
        self.hidden_size = c.hidden

        self.tok = nn.Embedding(c.vocab_size, c.hidden, padding_idx=PAD_TOKEN)
        self.pos = nn.Embedding(c.max_len, c.hidden)
        self.drop = nn.Dropout(c.dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=c.hidden, nhead=c.heads, dim_feedforward=c.ffn,
            dropout=c.dropout, activation="gelu",
            batch_first=True,
            norm_first=True,      # pre-LN: stable without a warmup babysitter
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=c.layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(c.hidden)
        self.lm_head = nn.Linear(c.hidden, N_BASES)   # head #1, thrown away later

        self.apply(self._init)
        # After _init, so the zero-init on its output layer survives: the point
        # of zeroing it is that the model starts bit-identical to the
        # sequence-only body, and self.apply would overwrite that with 0.02
        # normals.
        self.msa_proj = MsaProjection(c.hidden) if c.msa_input else None

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    # ── the DnaEncoder protocol ──────────────────────────────────────────────
    def embed(self, tokens: torch.Tensor, padded: bool = True,
              profile: torch.Tensor | None = None) -> torch.Tensor:
        """(B, L) -> (B, L, hidden). No head. Stage 2 and the frozen probe.

        profile is the (B, L, 6) MSA column profile for the msa-input arm, added
        to the token embedding. Required when the model was built with
        msa_input, and rejected otherwise: a profile silently dropped would make
        rung 5 train as rung 4 and report it as an alignment result.

        padded=False promises the batch holds no PAD token, so no padding mask
        is built. Any mask, even an all-False one, rules out the flash
        attention kernel, and attention is ~40% of a pre-training step. The
        caller has to know this from the CPU copy: checking the GPU tensor here
        would sync with the host every step. Leave it True when unsure.
        """
        B, L = tokens.shape
        if L > self.cfg.max_len:
            raise ValueError(f"sequence {L} > max_len {self.cfg.max_len}")
        if (profile is None) != (self.msa_proj is None):
            raise ValueError(
                f"msa_input={self.cfg.msa_input} but profile="
                f"{'None' if profile is None else tuple(profile.shape)}")
        pos = torch.arange(L, device=tokens.device).unsqueeze(0).expand(B, L)
        h = self.tok(tokens) + self.pos(pos)
        if self.msa_proj is not None:
            h = h + self.msa_proj(profile)
        h = self.drop(h)
        mask = (tokens == PAD_TOKEN) if padded else None
        h = self.encoder(h, src_key_padding_mask=mask)
        return self.norm(h)

    def logits(self, tokens: torch.Tensor, padded: bool = True,
               profile: torch.Tensor | None = None) -> torch.Tensor:
        """(B, L) -> (B, L, 4). Head #1. `padded` and `profile` as in embed()."""
        return self.lm_head(self.embed(tokens, padded, profile))

    def adapter_modules(self) -> list[nn.Module]:
        """What 'adapter' fine-tuning unfreezes: the last two blocks + final norm."""
        return [*self.encoder.layers[-2:], self.norm]

    # ── checkpointing ────────────────────────────────────────────────────────
    def save(self, path, **extra) -> None:
        torch.save({"cfg": asdict(self.cfg),
                    "state": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path, map_location="cpu", strict: bool = True):
        ck = torch.load(path, map_location=map_location, weights_only=False)
        m = cls(ModelConfig(**ck["cfg"]))
        m.load_state_dict(ck["state"], strict=strict)
        return m, ck


def mask_tokens(tokens: torch.Tensor, rng: torch.Generator, p: float = 0.15):
    """BERT masking, adapted for DNA.

    Returns (inputs, targets) where targets is -100 everywhere we don't score.

    Two DNA-specific details:
      * Targets are collapsed to 0-3 with `% 6`, so a soft-masked `a` (id 6) has
        target A (0). The model predicts the BASE; the case is an input feature,
        not something to predict.
      * N and PAD are never masked: there is no right answer there.
    """
    maskable = tokens < N_TOKEN  # 0-3 ... plus repeats, added next
    maskable |= (tokens >= 6) & (tokens <= 9)

    # Built with torch.where, never boolean-mask indexing: `x[mask] = ...` and
    # `int(mask.sum())` each force a GPU->host sync, and a sync every step stops
    # the CPU from sampling the next batch while the GPU trains on this one.
    r = torch.rand(tokens.shape, generator=rng, device=tokens.device)
    chosen = maskable & (r < p)

    targets = torch.where(chosen, tokens % 6, -100)   # 6..9 -> 0..3, 0..3 unchanged

    # 80 / 10 / 10 as in BERT: MASK / random base / unchanged. The 10% unchanged
    # is what stops the model only ever looking at MASK positions.
    r2 = torch.rand(tokens.shape, generator=rng, device=tokens.device)
    rand_base = torch.randint(0, N_BASES, tokens.shape, generator=rng,
                              device=tokens.device, dtype=tokens.dtype)
    inputs = torch.where(chosen & (r2 < 0.8), MASK_TOKEN, tokens)
    inputs = torch.where(chosen & (r2 >= 0.8) & (r2 < 0.9), rand_base, inputs)
    return inputs, targets


def weighted_mlm_loss(logits: torch.Tensor, targets: torch.Tensor,
                       weights: torch.Tensor | None = None) -> torch.Tensor:
    """Cross-entropy at masked positions only, times the conservation weight.

    Conservation weighting, in four lines. Pass weights=None for the
    uniform control arm.
    """
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_tgt = targets.reshape(-1)
    per_pos = F.cross_entropy(flat_logits, flat_tgt,
                              ignore_index=-100, reduction="none")
    # Ignored positions come out of cross_entropy as exactly 0, so a 0/1 keep
    # mask folded into the weights gives the masked mean without indexing.
    # Boolean indexing and `if keep.any()` would each sync with the host.
    keep = (flat_tgt != -100).to(per_pos.dtype)
    w = keep if weights is None else weights.reshape(-1).to(per_pos.dtype) * keep
    # Weighted MEAN, not weighted sum: the loss stays comparable in magnitude to
    # the unweighted arm, so ln(4) = 1.386 still means "random guessing". With
    # nothing masked, both sums are 0 and the loss is 0 with the graph alive.
    return (per_pos * w).sum() / w.sum().clamp_min(1e-8)
