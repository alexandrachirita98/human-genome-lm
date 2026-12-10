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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/variant_summary.txt.gz")
    ap.add_argument("--out", default="data/variants/clinvar.parquet")
    ap.add_argument("--assembly", default="GRCh38")
    args = ap.parse_args()

    raw = Path(args.raw)
    if not raw.exists():
        raise SystemExit(f"{raw} missing. Download it on the LOGIN node:\n"
                         f"  curl -L -o {raw} {URL}")

    cols = ["Type", "ClinicalSignificance", "ReviewStatus", "Assembly",
            "Chromosome", "Start", "ReferenceAlleleVCF", "AlternateAlleleVCF",
            "GeneSymbol", "Name"]
    df = pd.read_csv(raw, sep="\t", usecols=cols, low_memory=False,
                     dtype={"Chromosome": str})
    print(f"raw rows                 {len(df):,}")

    df = df[df.Assembly == args.assembly]
    df = df[df.Type == "single nucleotide variant"]
    print(f"GRCh38 SNVs              {len(df):,}")

    sig = df.ClinicalSignificance.str.lower().str.strip()
    df = df.assign(label=sig.map(
        lambda s: 1 if s in PATHOGENIC else (0 if s in BENIGN else -1)))
    n_vus = int((df.label == -1).sum())
    df = df[df.label >= 0]
    print(f"labelled (VUS dropped: {n_vus:,})  {len(df):,}")

    df = df.assign(review_stars=df.ReviewStatus.str.lower().str.strip().map(STARS)
                   .fillna(0).astype(int))
    df = df[df.review_stars >= 1]
    print(f"review_stars >= 1        {len(df):,}")

    for c in ("ReferenceAlleleVCF", "AlternateAlleleVCF"):
        df = df[df[c].isin(list("ACGT"))]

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

    out = pd.DataFrame({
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
    out = out[out.chrom.isin(TRAIN + ["chr21", "chr22"])]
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
