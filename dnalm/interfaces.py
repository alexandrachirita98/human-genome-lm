"""The four contracts. Agreed up front, changed only by consensus.

Nothing here has an implementation. Each real module imports the protocol it
implements, so a signature drift is a type error, not a surprise at scoring time.
"""
from __future__ import annotations

from typing import Protocol, Literal, TypedDict

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# 1. The genome sampler            (owner: C  →  everyone)
# ─────────────────────────────────────────────────────────────────────────────
Split = Literal["train", "val", "test"]


class GenomeSampler(Protocol):
    """Draws DNA windows. Tokens are uint8 ids, not characters."""

    vocab_size: int
    window: int

    def sample(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Return (tokens, weights).

        tokens  : int64  (n, window)  token ids in [0, vocab_size)
        weights : float32 (n, window)  per-position loss weight (stage 3)
        """
        ...

    def fetch(self, chrom: str, start: int, end: int) -> np.ndarray:
        """One specific interval, for variant scoring. int64 (end - start,)."""
        ...


# ─────────────────────────────────────────────────────────────────────────────
# 2. The model's embed / logits calls   (owner: A  →  B, D)
# ─────────────────────────────────────────────────────────────────────────────
class DnaEncoder(Protocol):
    """The body. Two calls, plus which modules stage 2 may adapt; nothing
    else is public API."""

    hidden_size: int

    def logits(self, tokens):      # (B, L) int64 -> (B, L, 4) float
        """Per-position base probabilities from head #1. Stage 1 + zero-shot."""
        ...

    def embed(self, tokens):       # (B, L) int64 -> (B, L, hidden_size) float
        """Hidden states, no head. Stage 2 and the frozen probe."""
        ...

    def adapter_modules(self):     # -> list[nn.Module]
        """The modules 'adapter' fine-tuning unfreezes (typically the top
        blocks + final norm). Read by dnalm.encoders.set_trainable."""
        ...


# ─────────────────────────────────────────────────────────────────────────────
# 3. The variants table             (owner: D  →  B)
# ─────────────────────────────────────────────────────────────────────────────
class VariantRow(TypedDict):
    """One row. These column names are frozen: downstream code indexes them."""
    chrom: str  # "chr17"
    pos: int  # 1-based, as ClinVar/VCF gives it
    ref: str  # "A"  single base
    alt: str  # "G"  single base
    label: int  # 1 pathogenic, 0 benign
    consequence: str  # missense|synonymous|splice|intronic|utr|intergenic
    gene: str  # HGNC symbol or "" for intergenic
    split: Split  # chromosome-based; see variants.py
    source: str  # clinvar|traitgym|brca1
    review_stars: int  # ClinVar review status, >= 1 enforced


# ─────────────────────────────────────────────────────────────────────────────
# 4. The evaluator                  (owner: D  →  everyone)
# ─────────────────────────────────────────────────────────────────────────────
class MetricsRow(TypedDict):
    stratum: str        # "all" or a consequence category
    n: int
    n_pos: int
    # IMPORTANT: AUPRC is meaningless without this printed next to it
    pos_rate: float
    auroc: float
    auprc: float
    auroc_lo: float     # 95% bootstrap CI
    auroc_hi: float
    auprc_lo: float
    auprc_hi: float


def evaluate(scores, variants, *, n_boot: int = 1000) -> list[MetricsRow]:
    """Stratified metrics. One row per consequence category, plus 'all'.

    Never returns a single global number on its own: an AUPRC without its
    pos_rate is not a result.
    """
    raise NotImplementedError
