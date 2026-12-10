#!/usr/bin/env python3
"""Stage-7 gate: the variants table.

Every failure here is of the form "the table looks fine and the labels are
wrong", which no later gate can detect. Run as a script: it prints the
breakdowns you need to eyeball.
"""
from __future__ import annotations

import sys

import numpy as np

from dnalm.variants import gene_disjoint_split, load

MIN_TEST = 1000


def main() -> int:
    df = load()
    print(f"  {len(df):,} variants")

    # 1. pos_rate, printed, because it travels with every AUPRC forever.
    print(f"  pos_rate overall {df.label.mean():.3f}  "
          f"IMPORTANT: print this next to every AUPRC")
    if not 0.05 < df.label.mean() < 0.60:
        print("  FAIL: pos_rate is implausible. Check the PATHOGENIC/BENIGN sets.")
        return 1

    # 2. Labels are binary. A -1 surviving means a VUS slipped through as a
    #    label, which poisons training with "nobody knows the answer".
    assert set(df.label.unique()) == {0, 1}, df.label.unique()
    print("  OK: labels are exactly {0, 1}: no VUS leaked in")

    # 3. Review-quality floor: 0-star is one unreviewed submission.
    assert df.review_stars.min() >= 1, df.review_stars.min()
    print(f"  OK: review_stars >= 1 (min {df.review_stars.min()}, "
          f"median {int(df.review_stars.median())})")

    # 4. SNVs only, single bases, ref != alt.
    assert df.ref.isin(list("ACGT")).all() and df.alt.isin(list("ACGT")).all()
    assert (df.ref != df.alt).all(), "a ref==alt row is not a variant"
    print("  OK: every row is a single-base SNV with ref != alt")

    # 5. Coordinates are 1-based and chromosomes are chr-prefixed. Stage 8
    #    subtracts 1 to index the 0-based memmap, so this is load-bearing.
    assert (df.pos >= 1).all(), "pos must be 1-based as ClinVar gives it"
    assert df.chrom.str.startswith("chr").all(), "missing 'chr' prefix"
    print("  OK: 1-based positions, chr-prefixed chromosomes")

    # 6. No duplicate variants. A duplicate that straddles the split boundary is
    #    a leak the chromosome check below cannot see.
    dups = int(df.duplicated(["chrom", "pos", "ref", "alt"]).sum())
    assert dups == 0, f"{dups} duplicate variants"
    print("  OK: no duplicate (chrom, pos, ref, alt)")

    # 7. The split must not leak. Chromosome-disjoint, by construction.
    tr = set(df[df.split == "train"].chrom)
    va = set(df[df.split == "val"].chrom)
    te = set(df[df.split == "test"].chrom)
    leak = (tr & te) | (tr & va) | (va & te)
    assert not leak, f"chromosome leak: {leak}"
    print(f"  OK: chromosome split clean: {len(tr)} train chroms, "
          f"val {sorted(va)}, test {sorted(te)}")

    # 8. The test split must be big enough to produce a usable CI.
    n_test = int((df.split == "test").sum())
    if n_test < MIN_TEST:
        print(f"  FAIL: test split has only {n_test} variants. If it is near "
              f"zero, the chromosome strings have no 'chr' prefix.")
        return 1
    print(f"  OK: test split {n_test:,} variants "
          f"(pos_rate {df[df.split == 'test'].label.mean():.3f})")

    # 9. Every split carries BOTH classes, or AUROC is undefined on it and the
    #    bootstrap in stage 8 raises from inside a loop where it is hard to read.
    for s in ("train", "val", "test"):
        u = df[df.split == s].label.nunique()
        assert u == 2, f"split {s} has {u} class(es), metrics undefined"
    print("  OK: every split has both classes")

    # 10. Per-consequence breakdown. The one table we must never collapse.
    print("\n  by consequence (the stratification stage 8 reports):")
    g = df.groupby("consequence").agg(n=("label", "size"),
                                      pos_rate=("label", "mean"))
    print("  " + g.round(3).to_string().replace("\n", "\n  "))
    if int((g.n >= 30).sum()) < 3:
        print("  FAIL: fewer than 3 usable strata. Check the consequence parser.")
        return 1

    # 11. The stricter gene-disjoint split, for the paralogue problem that a
    #     chromosome split does not solve.
    gs = gene_disjoint_split(df)
    gt = set(gs[gs.gene_split == "train"].gene) - {""}
    ge = set(gs[gs.gene_split == "test"].gene) - {""}
    assert not (gt & ge), f"gene leak: {sorted(gt & ge)[:5]}"
    print(f"\n  OK: gene-disjoint split clean: {len(gt):,} train genes, "
          f"{len(ge):,} test genes")

    # 12. That split must be DETERMINISTIC across calls. A shuffle-based split
    #     would reassign genes every time ClinVar releases, so numbers measured
    #     before and after a release would not be comparable.
    again = gene_disjoint_split(df)
    assert (gs.gene_split == again.gene_split).all(), \
        "FAIL: gene_disjoint_split is not deterministic"
    print("  OK: gene-disjoint split is deterministic")

    print("\n  OK: stage 7 gate passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
