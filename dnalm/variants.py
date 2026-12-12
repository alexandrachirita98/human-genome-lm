"""Variant loading and splits. Produces rows matching interfaces.VariantRow."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

REQUIRED = ["chrom", "pos", "ref", "alt", "label", "consequence", "gene",
            "split", "source", "review_stars"]


def load(path="data/variants/clinvar.parquet", split: str | None = None,
         sources: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_parquet(path)
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing frozen columns: {sorted(missing)}")
    if split:
        df = df[df.split == split]
    if sources:
        df = df[df.source.isin(sources)]
    return df.reset_index(drop=True)


def gene_disjoint_split(df: pd.DataFrame, test_frac: float = 0.15,
                        seed: int = 0) -> pd.DataFrame:
    """A second, stricter split: no gene appears in both train and test.

    Why bother when we already split by chromosome? Because a chromosome split
    still lets a paralogous family straddle it. Hashing the gene name gives a
    deterministic assignment that doesn't change when the table grows, which a
    shuffle-based split would.
    """
    def bucket(gene: str) -> str:
        if not gene:
            return "train"
        h = hashlib.sha256(f"{seed}:{gene}".encode()).digest()
        u = int.from_bytes(h[:8], "big") / 2 ** 64
        return "test" if u < test_frac else "train"

    return df.assign(gene_split=df.gene.fillna("").map(bucket))


def load_traitgym(path="data/variants/traitgym.parquet") -> pd.DataFrame:
    """Non-coding variants.

    WARNING: Label this a TRANSFER TEST, not a held-out split. Our ClinVar
    training labels are overwhelmingly coding and splice; TraitGym is non-coding
    with splice removed. That is a distribution shift, and calling it a held-out
    split would be wrong in the paper.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} missing. Fetch from HuggingFace on the LOGIN node:\n"
            f"  python -c \"import datasets; "
            f"datasets.load_dataset('songlab/TraitGym','mendelian_traits')\"")
    df = pd.read_parquet(p)
    return df.assign(source="traitgym", split="transfer")
