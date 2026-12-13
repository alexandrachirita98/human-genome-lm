"""phyloP / phastCons -> per-position loss weights.

The recipe, from GPN-Star (stage 3.1):

    weight ∝ (0.1 if repeat else 1) × max(phyloP, 1) × (phastCons_7bp + 0.1)
             └── 10× down ──┘        └── conserved up ──┘  └ keeps neutral alive ┘

Two things to know about it:

* The 0.1 repeat weight was INHERITED by GPN-Star from its predecessor and
  never ablated. `repeat_weight` is therefore a first-class knob here, because
  testing it is one of our two contributions.
* phastCons is smoothed over 7 bp because a single-position phastCons value is
  noisy; the window is what the paper uses.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class ConservationConfig:
    phylop: str | Path = "data/raw/phyloP.bw"
    phastcons: str | Path = "data/raw/phastCons.bw"
    repeat_weight: float = 0.1     # IMPORTANT: the un-ablated constant. Our experiment.
    phylop_floor: float = 1.0      # max(phyloP, floor)
    phastcons_eps: float = 0.1     # keeps neutral positions from going to zero
    smooth_bp: int = 7             # phastCons smoothing window
    enabled: bool = True           # False => uniform weights (the A/B control)


class ConservationWeights:
    """Opens the bigWigs lazily, once per worker process.

    bigWig handles are NOT fork-safe, so we open on first use inside whichever
    process is asking. This is why a DataLoader with workers doesn't explode.
    """

    def __init__(self, cfg: ConservationConfig | None = None):
        self.cfg = cfg or ConservationConfig()
        self._bw: dict[str, object] | None = None
        self._chrom_lens: dict[str, dict[str, int]] = {}
        self._backend: str | None = None

    def _handles(self):
        if self._bw is None:
            for p in (self.cfg.phylop, self.cfg.phastcons):
                if not Path(p).exists():
                    raise FileNotFoundError(f"Missing conservation track: {p}")
            try:
                import pyBigWig
                self._backend = "pybigwig"
                self._bw = {
                    "phylop": pyBigWig.open(str(self.cfg.phylop)),
                    "phastcons": pyBigWig.open(str(self.cfg.phastcons)),
                }
            except ImportError:
                import oxbow as ox
                self._backend = "oxbow"
                self._bw = {
                    "phylop": ox.from_bigwig(str(self.cfg.phylop)),
                    "phastcons": ox.from_bigwig(str(self.cfg.phastcons)),
                }
                for key, handle in self._bw.items():
                    cs = handle.chrom_sizes
                    self._chrom_lens[key] = cs if isinstance(cs, dict) else dict(cs)
        return self._bw

    def _track(self, name: str, chrom: str, start: int, end: int) -> np.ndarray:
        bw = self._handles()[name]
        if self._backend == "pybigwig":
            try:
                vals = bw.values(chrom, start, end, numpy=True)
            except RuntimeError:          # interval off the end of the chromosome
                return np.zeros(end - start, dtype=np.float32)
            return np.nan_to_num(np.asarray(vals, dtype=np.float32), nan=0.0)

        # oxbow backend: mirror pyBigWig's exact off-chromosome RuntimeError -> zeros behavior
        n = end - start
        clen = self._chrom_lens[name].get(chrom)
        if clen is None or start < 0 or end > clen or n <= 0:
            return np.zeros(max(0, n), dtype=np.float32)

        df = bw.regions(f"{chrom}:{start + 1}-{end}").to_pandas()
        out = np.zeros(n, dtype=np.float32)
        if not df.empty:
            s = np.maximum(df["start"].to_numpy(), start) - start
            e = np.minimum(df["end"].to_numpy(), end) - start
            v = np.nan_to_num(df["value"].to_numpy(), nan=0.0).astype(np.float32)
            for si, ei, vi in zip(s, e, v):
                if ei > si:
                    out[si:ei] = vi
        return out

    def phylop(self, chrom: str, start: int, end: int) -> np.ndarray:
        """Raw phyloP. Also used directly as a baseline column in evaluate.py."""
        return self._track("phylop", chrom, start, end)

    def weights(self, chrom: str, start: int, end: int,
                tokens: np.ndarray) -> np.ndarray:
        """Per-position loss weight, mean-normalised to 1.0.

        tokens carries the repeat mask (lowercase bases, ids 6-9), so no second
        file is needed. PAD is 10 and must stay out of that range: windows at a
        chromosome edge are PAD-filled, and because these weights are
        mean-normalised, counting PAD as repeat would move the normaliser and so
        rescale the weights at every real position in the window.
        """
        n = end - start
        if not self.cfg.enabled:
            return np.ones(n, dtype=np.float32)

        c = self.cfg
        phylop = np.maximum(self._track("phylop", chrom, start, end), c.phylop_floor)
        phast = self._track("phastcons", chrom, start, end)

        if c.smooth_bp > 1:                        # centred moving average
            k = np.ones(c.smooth_bp, dtype=np.float32) / c.smooth_bp
            phast = np.convolve(phast, k, mode="same")

        is_repeat = (tokens >= 6) & (tokens <= 9)
        rep = np.where(is_repeat, c.repeat_weight, 1.0).astype(np.float32)

        w = rep * phylop * (phast + c.phastcons_eps)
        # Mean-normalise so the learning rate means the same thing whatever the
        # weighting scheme is. Without this, turning weights on silently
        # rescales the gradient and the A/B comparison is confounded.
        m = float(w.mean())
        return (w / m if m > 0 else np.ones(n, dtype=np.float32)).astype(np.float32)
