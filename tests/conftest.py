"""Fixtures shared by the gates.

The corpus and the MSA track are both gitignored and live on the cluster, so
anything that must run on a laptop builds a small synthetic pair here instead.
Tests needing the real thing take `real_corpus` and skip when it is absent.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, ".")
from scripts.build_msa import build as build_msa        # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SPECIES = ["hg38", "panTro6", "mm39", "canFam6"]


@pytest.fixture(scope="session")
def synthetic(tmp_path_factory) -> dict:
    """A 4 kb chr22 and a 4-species MAF built from the same sequence, so the
    reference-row gate has something to check on a machine with no data/."""
    root = tmp_path_factory.mktemp("synthetic")
    corpus, msa = root / "corpus", root / "msa"
    corpus.mkdir()
    msa.mkdir()

    rng = np.random.default_rng(0)
    length = 4096
    bases = rng.integers(0, 4, length).astype(np.uint8)
    # Soft-mask a stretch, as hg38 does: tokens 6-9 must still match the MSA's
    # uppercase reference row after the `% 6` fold.
    tokens = bases.copy()
    tokens[1000:1500] += 6
    tokens.tofile(corpus / "chr22.u8")
    (corpus / "index.json").write_text(json.dumps(
        {"vocab_size": 11, "mask_token": 5, "pad_token": 10,
         "chroms": {"chr22": {"path": "chr22.u8", "length": length,
                              "n_frac": 0.0, "repeat_frac": 0.122,
                              "gc_frac": 0.5}}}))

    # One MAF block per 512 bp, with an insertion in the non-reference rows so
    # the gate exercises the gap-column drop rather than a trivial copy.
    text = "".join("ACGT"[b] for b in bases)
    maf = msa / "chr22.maf.gz"
    with gzip.open(maf, "wt") as fh:
        fh.write("##maf version=1\n")
        for start in range(0, length, 512):
            chunk = text[start:start + 512]
            fh.write("\na score=0\n")
            fh.write(f"s hg38.chr22 {start} {len(chunk)} + {length} {chunk}\n")
            for n, sp in enumerate(SPECIES[1:]):
                row = list(chunk)
                row[7] = "-"                    # a deletion in this species
                # Substitutions every 10th column, more of them the further the
                # species is from human, so the profile has non-unanimous
                # columns for the blinding gate to act on.
                for i in range(10 + n, len(row), 10):
                    row[i] = "ACGT"[("ACGT".index(row[i]) + 1 + n) % 4]
                fh.write(f"s {sp}.chr22 {start} {len(chunk) - 1} + {length} "
                         f"{''.join(row)}\n")
    build_msa(maf, length, SPECIES, msa / "chr22.u8")
    (msa / "index.json").write_text(json.dumps(
        {"chr22": {"file": "chr22.u8", "length": length,
                   "n_species": len(SPECIES), "species": SPECIES}}))
    return {"corpus": corpus, "msa": msa, "length": length, "tokens": tokens}


@pytest.fixture(scope="session")
def corpus_dir(synthetic) -> Path:
    return synthetic["corpus"]


@pytest.fixture(scope="session")
def msa_dir(synthetic) -> Path:
    return synthetic["msa"]


@pytest.fixture(scope="session")
def real_corpus() -> Path:
    p = REPO / "data" / "corpus"
    if not (p / "index.json").exists():
        pytest.skip("no data/corpus: run this one on the cluster")
    return p


@pytest.fixture(scope="session")
def real_msa() -> Path:
    p = REPO / "data" / "msa"
    if not (p / "index.json").exists():
        pytest.skip("no data/msa: run this one on the cluster")
    return p
