"""The MSA input track (Benegas et al. 2025, Nat Biotechnol 43:1960-1965).

conserve.py tells the model which positions matter. This tells it what 100
other mammals actually have there.

Encoded as a per-position column profile (fractions of A/C/G/T/gap/missing)
rather than per-species embeddings: permutation-invariant across species,
unaffected by a species missing from the file, and the same statistic phyloP is
derived from, so a null result is informative rather than an artefact.

Gap and missing are separate channels on purpose. A gap means a species deleted
the base, which is evidence; missing means we could not align it there, which is
absence of evidence. Merging them teaches the model that unalignable regions are
deleted everywhere.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

N_CHANNELS = 6      # A C G T gap missing
# multiz100way. Only used when a caller cannot name the track's own count;
# MsaTrack.n_species(chrom) is the real one.
N_SPECIES_DEFAULT = 100


class MsaTrack:
    # Reuses the corpus alphabet so one LUT serves both; PAD is free here
    # because an alignment column has no padding of its own.
    GAP, MISSING = 10, 4

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.index = json.loads((self.root / "index.json").read_text())
        self._open: dict[str, np.memmap] = {}

    def _arr(self, chrom: str) -> np.memmap:
        if chrom not in self._open:
            m = self.index[chrom]
            self._open[chrom] = np.memmap(
                self.root / m["file"], dtype=np.uint8, mode="r",
                shape=(m["n_species"], m["length"]))
        return self._open[chrom]

    def n_species(self, chrom: str) -> int:
        return int(self.index[chrom]["n_species"])

    def fetch(self, chrom: str, start: int, end: int) -> np.ndarray:
        """(n_species, end - start) uint8. Out of range pads with MISSING, so a
        window at a chromosome edge behaves like an unaligned region."""
        a = self._arr(chrom)
        out = np.full((a.shape[0], end - start), self.MISSING, dtype=np.uint8)
        lo, hi = max(0, start), min(a.shape[1], end)
        if hi > lo:
            out[:, lo - start:hi - start] = a[:, lo:hi]
        return out

    def profile(self, chrom: str, start: int, end: int) -> np.ndarray:
        """(end - start, 6) float32 column profile."""
        cols = self.fetch(chrom, start, end)
        n_sp, L = cols.shape
        out = np.zeros((L, N_CHANNELS), dtype=np.float32)
        for ch, code in enumerate((0, 1, 2, 3, self.GAP, self.MISSING)):
            out[:, ch] = (cols == code).sum(axis=0)
        # Divide by the species COUNT, not the aligned count: a position where
        # only 3 of 100 species align must not look as confident as one where
        # all 100 agree. The missing channel carries that distinction.
        return out / float(n_sp)


class MsaProjection(nn.Module):
    """6 channels -> hidden, added to the token embedding.

    Zero-initialised output layer: at step 0 the model is bit-identical to the
    sequence-only body, so rung 5 and rung 4 start from the same loss and any
    later difference is caused by the alignment and nothing else.
    """

    def __init__(self, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_CHANNELS, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, profile: torch.Tensor) -> torch.Tensor:
        return self.net(profile)


def blind_reference_row(profile: np.ndarray, pos: int, n_species: int,
                        human_base: int | None = None) -> None:
    """Remove the human base's contribution at a masked position, in place.

    Without this, masking the token track teaches nothing: the model reads the
    human allele out of the alignment's own reference row and the zero-shot
    score measures a lookup rather than a prediction. It has to be applied
    identically in training and in scoring, or it is ordinary train/test skew.

    human_base is the reference token 0-3. Passing it matters at positions where
    the human allele is the minority one, where guessing from the profile's
    largest channel would subtract a row belonging to some other species.
    """
    if n_species < 2:
        raise ValueError("cannot blind the reference row of a 1-species alignment")
    col = profile[pos]
    base = int(np.argmax(col[:4])) if human_base is None else int(human_base)
    # The reference row contributed exactly 1/n_species to the channel holding
    # the human base. Subtract it, then renormalise over the remaining rows so
    # the column still sums to 1.
    col[base] -= 1.0 / n_species
    col *= n_species / (n_species - 1.0)
    np.clip(col, 0.0, 1.0, out=col)


def blind_reference_rows(profiles: np.ndarray, pos: int, n_species: int,
                         human_bases: np.ndarray | None = None) -> None:
    """blind_reference_row over a (B, L, 6) batch, in place."""
    for b in range(profiles.shape[0]):
        blind_reference_row(profiles[b], pos, n_species,
                            None if human_bases is None else human_bases[b])


def blind_masked_columns(profile, targets, n_species: int | None = None):
    """Blind the reference row wherever the token track is masked (torch, batched).

    The trap this closes is the one failure in the stage that produces
    good-looking numbers: masking a token leaves the human base sitting in the
    alignment's own reference row, so the model reads the answer off the
    alignment, AUPRC jumps, and nothing warns you. `targets` is mask_tokens'
    output, -100 at every unscored position and the true base 0-3 elsewhere, so
    it says both where to blind and which channel to take the row out of.

    Vectorised and sync-free: a per-position Python loop here would cost a
    GPU->host sync every step.
    """
    if profile is None:
        return None
    import torch

    n = float(n_species if n_species is not None else N_SPECIES_DEFAULT)
    scored = targets >= 0                                   # (B, L)
    base = targets.clamp_min(0).unsqueeze(-1)               # (B, L, 1)
    one_hot = torch.zeros_like(profile).scatter_(-1, base, 1.0)
    out = profile - one_hot * (scored.unsqueeze(-1) / n)
    # Renormalise over the remaining rows only where a row was removed, so the
    # column still sums to 1 and an unmasked column is untouched.
    scale = torch.where(scored, n / (n - 1.0), 1.0).unsqueeze(-1)
    return (out * scale).clamp_(0.0, 1.0)
