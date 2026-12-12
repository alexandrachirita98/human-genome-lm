"""Memory-mapped genome + window sampler. Implements GenomeSampler."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .conserve import ConservationConfig, ConservationWeights

# Must match scripts/build_corpus.py. Importing from here would be nicer, but
# the script runs without the package installed, so we duplicate and test.
VOCAB_SIZE = 11
MASK_TOKEN = 5
PAD_TOKEN = 10
N_TOKEN = 4

# Splits by CHROMOSOME, never random: a random split leaks genes across
# train/test and the model scores well by recognising the gene.
TRAIN_CHROMS = [f"chr{i}" for i in range(1, 21)] + ["chrX", "chrY"]
VAL_CHROMS = ["chr21"]
TEST_CHROMS = ["chr22"]
SPLIT_CHROMS = {"train": TRAIN_CHROMS, "val": VAL_CHROMS, "test": TEST_CHROMS}

# Reverse complement, in token space. A<->T, C<->G, repeat case preserved,
# N/MASK/PAD map to themselves.
RC_LUT = np.array([3, 2, 1, 0, 4, 5, 9, 8, 7, 6, 10], dtype=np.int64)


def reverse_complement(tokens: np.ndarray) -> np.ndarray:
    """Reverse the order and swap each base."""
    return RC_LUT[tokens[..., ::-1]]


@dataclass
class GenomeConfig:
    corpus: str | Path = "data/corpus"
    window: int = 1024
    split: str = "train"
    max_n_frac: float = 0.05        # reject windows that are mostly assembly gap
    rc_augment: bool = True         # 50% reverse complement
    sampling: str = "uniform"       # uniform | conserved
    conserved_frac: float = 0.95    # of windows, when sampling == "conserved"
    conserved_index: str | Path = "data/corpus/conserved_windows.npz"
    conservation: ConservationConfig = field(default_factory=ConservationConfig)


class Genome:
    """One instance per process. Memmaps are cheap; bigWigs are opened lazily."""

    def __init__(self, cfg: GenomeConfig | None = None):
        self.cfg = cfg or GenomeConfig()
        self.window = self.cfg.window
        self.vocab_size = VOCAB_SIZE

        root = Path(self.cfg.corpus)
        self.index = json.loads((root / "index.json").read_text())
        avail = self.index["chroms"]

        self.chroms = [c for c in SPLIT_CHROMS[self.cfg.split] if c in avail]
        if not self.chroms:
            raise ValueError(
                f"split {self.cfg.split!r} wants {SPLIT_CHROMS[self.cfg.split]} "
                f"but the corpus only has {sorted(avail)}")

        self._mm = {
            c: np.memmap(root / avail[c]["path"], dtype=np.uint8, mode="r")
            for c in self.chroms
        }
        self.lengths = {c: int(avail[c]["length"]) for c in self.chroms}

        # Sample chromosomes in proportion to their length, so every base is
        # equally likely, not every chromosome.
        tot = sum(self.lengths.values())
        self._p = np.array([self.lengths[c] / tot for c in self.chroms])

        self.conservation = ConservationWeights(self.cfg.conservation)
        self._cons_windows = self._load_conserved_index()

    # ── conserved-window index ───────────────────────────────────────────────
    def _load_conserved_index(self):
        if self.cfg.sampling != "conserved":
            return None
        p = Path(self.cfg.conserved_index)
        if not p.exists():
            raise FileNotFoundError(
                f"{p} missing. Build it with:\n"
                f"  python -m dnalm.genome build-conserved-index")
        z = np.load(p, allow_pickle=True)
        keep = np.isin(z["chrom"], self.chroms)
        if not keep.any():
            raise ValueError(f"conserved index has no windows on {self.chroms}")
        return {"chrom": z["chrom"][keep], "start": z["start"][keep]}

    # ── the GenomeSampler protocol ───────────────────────────────────────────
    def fetch(self, chrom: str, start: int, end: int) -> np.ndarray:
        """One interval, zero-padded if it runs off either end."""
        mm = self._mm.get(chrom)
        if mm is None:                       # chromosome outside this split
            import numpy as _np
            root = Path(self.cfg.corpus)
            meta = self.index["chroms"][chrom]
            mm = self._mm[chrom] = _np.memmap(
                root / meta["path"], dtype=_np.uint8, mode="r")
            self.lengths[chrom] = int(meta["length"])

        n = self.lengths[chrom]
        lo, hi = max(0, start), min(n, end)
        core = np.asarray(mm[lo:hi], dtype=np.int64)
        if lo == start and hi == end:
            return core
        return np.concatenate([
            np.full(lo - start, PAD_TOKEN, dtype=np.int64),
            core,
            np.full(end - hi, PAD_TOKEN, dtype=np.int64),
        ])

    def _draw_locus(self, rng) -> tuple[str, int]:
        if self._cons_windows is not None and rng.random() < self.cfg.conserved_frac:
            i = rng.integers(len(self._cons_windows["start"]))
            return str(self._cons_windows["chrom"][i]), int(self._cons_windows["start"][i])
        c = self.chroms[rng.choice(len(self.chroms), p=self._p)]
        return c, int(rng.integers(0, max(1, self.lengths[c] - self.window)))

    def sample(self, n: int, rng: np.random.Generator):
        """(tokens int64 (n, W), weights float32 (n, W)). Rejects gappy windows."""
        W = self.window
        toks = np.empty((n, W), dtype=np.int64)
        wts = np.empty((n, W), dtype=np.float32)

        for i in range(n):
            for _attempt in range(50):
                chrom, start = self._draw_locus(rng)
                t = self.fetch(chrom, start, start + W)
                if (t == N_TOKEN).mean() <= self.cfg.max_n_frac:
                    break
            w = self.conservation.weights(chrom, start, start + W, t)
            if self.cfg.rc_augment and rng.random() < 0.5:
                t, w = reverse_complement(t), w[::-1].copy()
            toks[i], wts[i] = t, w
        return toks, wts


# ── build the conserved-window index (run once) ──────────────────────────────
def build_conserved_index(corpus="data/corpus", window=1024, stride=4096,
                          top_frac=0.05, out=None,
                          cfg: ConservationConfig | None = None) -> Path:
    """Bin the genome at `stride`, keep the top `top_frac` by mean phyloP.

    stride > window on purpose: a 4 kb stride over 3.1 Gb is ~760k candidate
    bins, which fits in memory and takes ~20 minutes. A stride equal to the
    window would quadruple that for no extra signal.
    """
    root = Path(corpus)
    index = json.loads((root / "index.json").read_text())
    cons = ConservationWeights(cfg)
    out = Path(out or root / "conserved_windows.npz")

    chrom_out, start_out, score_out = [], [], []
    train_set = set(TRAIN_CHROMS)
    for chrom, meta in index["chroms"].items():
        if chrom not in train_set:
            continue
        n = int(meta["length"])
        starts = np.arange(0, max(0, n - window), stride)
        print(f"  {chrom}: {len(starts):,} bins", flush=True)
        for s in starts:
            v = cons.phylop(chrom, int(s), int(s) + window)
            chrom_out.append(chrom)
            start_out.append(int(s))
            score_out.append(float(v.mean()))

    score = np.asarray(score_out, dtype=np.float32)
    thr = float(np.quantile(score, 1.0 - top_frac))
    keep = score >= thr
    np.savez_compressed(
        out,
        chrom=np.asarray(chrom_out)[keep],
        start=np.asarray(start_out)[keep],
        score=score[keep],
        threshold=np.float32(thr),
    )
    print(f"OK: {int(keep.sum()):,} / {len(score):,} windows kept "
          f"(mean phyloP >= {thr:.3f}) -> {out}")
    return out


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "build-conserved-index":
        build_conserved_index()
    else:
        print(__doc__)
