#!/usr/bin/env python3
"""ClinVar variant_summary.txt.gz -> data/variants/clinvar.parquet

Filters (stage 7.1):
  * SNVs only                          -- indels are out of scope
  * review_stars >= 1                  -- 0-star is one unreviewed submission
  * pathogenic|likely pathogenic -> 1
  * benign|likely benign         -> 0
  * "uncertain significance"     -> DISCARDED. Nobody knows the answer, so it
                                    cannot be a label.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

URL = ("https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/"
       "variant_summary.txt.gz")

# ClinVar's review status strings -> star count, per NCBI's own table.
STARS = {
    "practice guideline": 4,
    "reviewed by expert panel": 3,
    "criteria provided, multiple submitters, no conflicts": 2,
    "criteria provided, conflicting classifications": 1,
    "criteria provided, conflicting interpretations": 1,
    "criteria provided, single submitter": 1,
    "no assertion criteria provided": 0,
    "no classification provided": 0,
    "no assertion provided": 0,
}

PATHOGENIC = {"pathogenic", "likely pathogenic", "pathogenic/likely pathogenic"}
BENIGN = {"benign", "likely benign", "benign/likely benign"}

# ClinVar's molecular consequence -> our six buckets. We must report per
# category, never one global average.
CONSEQUENCE = {
    "missense variant": "missense",
    "synonymous variant": "synonymous",
    "splice donor variant": "splice",
    "splice acceptor variant": "splice",
    "intron variant": "intronic",
    "5 prime UTR variant": "utr",
    "3 prime UTR variant": "utr",
    "nonsense": "nonsense",
    "stop gained": "nonsense",
}

TRAIN = [f"chr{i}" for i in range(1, 21)] + ["chrX", "chrY"]


def split_of(chrom: str) -> str:
    return {"chr21": "val", "chr22": "test"}.get(chrom, "train")


def consequence(name: str) -> str:
    """Parse the HGVS-ish Name field. Crude, and good enough for bucketing."""
    s = str(name)
    if "p." in s and "=" not in s:
        return "missense"
    if "p.Ter" in s or "*" in s:
        return "nonsense"
    if "p.(=)" in s or "p.=" in s:
        return "synonymous"
    if "+1" in s or "+2" in s or "-1" in s or "-2" in s:
        return "splice"
    if "c." in s and ("+" in s or "-" in s):
        return "intronic"
    return "other"


COLS = ["Type", "ClinicalSignificance", "ReviewStatus", "Assembly",
        "Chromosome", "Start", "ReferenceAlleleVCF", "AlternateAlleleVCF",
        "GeneSymbol", "Name"]


class Counts:
    """The four row counters the stage-7 output prints, accumulated per chunk."""

    def __init__(self) -> None:
        self.raw = self.snv = self.labelled = self.starred = 0
        self.vus = 0
        self.acgt = 0      # survived both the ACGT and the ref != alt filters


def filter_chunk(df: pd.DataFrame, assembly: str, c: Counts) -> pd.DataFrame:
    """Every stage-7.1 filter, applied to one chunk.

    All of these are row-wise, so filtering per chunk and concatenating gives
    exactly the same table as filtering the whole frame at once. Doing it per
    chunk is what keeps peak memory at one chunk instead of the full 438 MB
    gzip expanded in RAM, which is what the OOM killer was reacting to.

    The `Name` column is dropped here, as soon as consequence() has read it:
    it is long HGVS text and by far the largest column, and nothing downstream
    needs the raw string.
    """
    c.raw += len(df)

    df = df[df.Assembly == assembly]
    df = df[df.Type == "single nucleotide variant"]
    c.snv += len(df)

    sig = df.ClinicalSignificance.str.lower().str.strip()
    df = df.assign(label=sig.map(
        lambda s: 1 if s in PATHOGENIC else (0 if s in BENIGN else -1)))
    c.vus += int((df.label == -1).sum())
    df = df[df.label >= 0]
    c.labelled += len(df)

    df = df.assign(review_stars=df.ReviewStatus.str.lower().str.strip().map(STARS)
                   .fillna(0).astype(int))
    df = df[df.review_stars >= 1]
    c.starred += len(df)

    for col in ("ReferenceAlleleVCF", "AlternateAlleleVCF"):
        df = df[df[col].isin(list("ACGT"))]
    # ref == alt is not a substitution. ClinVar carries a small number of rows
    # whose VCF allele columns are equal (placeholder or mismatched against
    # Type), and they pass the ACGT check above while describing no variant at
    # all. Stage 8 would score them as "the alternative allele is the reference
    # allele", whose LLR is 0 by construction, so they are pure noise in every
    # metric. The stage-7 gate asserts their absence; this is the filter that
    # makes that assertion true.
    df = df[df.ReferenceAlleleVCF != df.AlternateAlleleVCF]
    c.acgt += len(df)

    return pd.DataFrame({
        "chrom": "chr" + df.Chromosome.astype(str),
        "pos": df.Start.astype(int),
        "ref": df.ReferenceAlleleVCF,
        "alt": df.AlternateAlleleVCF,
        "label": df.label.astype(int),
        "consequence": df.Name.map(consequence),
        "gene": df.GeneSymbol.fillna("").astype(str).str.split(";").str[0],
        "review_stars": df.review_stars,
        "source": "clinvar",
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/variant_summary.txt.gz")
    ap.add_argument("--out", default="data/variants/clinvar.parquet")
    ap.add_argument("--assembly", default="GRCh38")
    ap.add_argument("--chunksize", type=int, default=500_000,
                    help="rows per read_csv chunk. Lower it if the build is "
                         "still OOM-killed on a memory-capped node.")
    args = ap.parse_args()

    raw = Path(args.raw)
    if not raw.exists():
        raise SystemExit(f"{raw} missing. Download it on the LOGIN node:\n"
                         f"  curl -L -o {raw} {URL}")

    # Read in chunks and filter each one before keeping it. ClinVar's TSV is
    # ~440 MB gzipped and several GB expanded, and `low_memory=False` buffers
    # every column before inferring dtypes: together that is an OOM on a shared
    # login node. The filters are all row-wise, so the result is identical.
    counts = Counts()
    kept = []
    # No `low_memory=False` here: it is what made the single-shot read buffer
    # every column before inferring dtypes, and pandas ignores it when
    # chunking anyway. Chromosome is the one column whose dtype must be pinned,
    # because chr 1-22 would otherwise infer as int in some chunks and object
    # in the chunk that first contains X, Y or MT.
    for chunk in pd.read_csv(raw, sep="\t", usecols=COLS,
                             dtype={"Chromosome": str},
                             chunksize=args.chunksize):
        out_chunk = filter_chunk(chunk, args.assembly, counts)
        if len(out_chunk):
            kept.append(out_chunk)
        del chunk

    print(f"raw rows                 {counts.raw:,}")
    print(f"GRCh38 SNVs              {counts.snv:,}")
    print(f"labelled (VUS dropped: {counts.vus:,})  {counts.labelled:,}")
    print(f"review_stars >= 1        {counts.starred:,}")
    print(f"ACGT SNVs, ref != alt    {counts.acgt:,}")

    if not kept:
        raise SystemExit(
            "no rows survived the filters. Check PATHOGENIC/BENIGN against\n"
            "  python -c \"import pandas as pd; "
            "print(pd.read_csv('%s', sep='\\t', "
            "usecols=['ClinicalSignificance'], nrows=200000)"
            ".ClinicalSignificance.value_counts().head(20))\"" % raw)

    df = pd.concat(kept, ignore_index=True)
    del kept

    out = df[df.chrom.isin(TRAIN + ["chr21", "chr22"])].copy()
    out["split"] = out.chrom.map(split_of)
    out = out.drop_duplicates(["chrom", "pos", "ref", "alt"])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)

    print(f"\nOK: {len(out):,} variants -> {args.out}")
    print(f"\npositives overall: {out.label.mean():.3f}   "
          f"IMPORTANT: print this next to every AUPRC")
    print("\nby split:")
    print(out.groupby("split").agg(n=("label", "size"), pos_rate=("label", "mean")))
    print("\nby consequence:")
    print(out.groupby("consequence").agg(n=("label", "size"),
                                         pos_rate=("label", "mean")))


if __name__ == "__main__":
    main()
