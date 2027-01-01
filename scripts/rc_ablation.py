#!/usr/bin/env python3
"""Compare an RC-averaged zero-shot run against a single-strand one.

Caduceus (Schiff et al. 2024, arXiv:2403.03234) argues a model that scores a
window differently from its reverse complement is wrong about the biology.
zero_shot_llr already averages both strands; this measures what that bought.
A tie is the finding that single-strand training learned the symmetry anyway.

    ./run.sh zeroshot runs/main/ckpt_final.pt --tag main-final
    ./run.sh zeroshot runs/main/ckpt_final.pt --tag main-norc --no-average-rc
    python scripts/rc_ablation.py --rc main-final --norc main-norc
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from dnalm.equivalence import verdict, report_line     # noqa: E402


def pick(path: Path) -> dict:
    rows = json.loads(path.read_text())
    for r in rows:
        if r.get("experiment") != "phyloP (baseline)":
            return r
    raise SystemExit(f"{path} has no model row")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rc", default="main-final", help="tag of the RC-averaged run")
    ap.add_argument("--norc", default="main-norc", help="tag of the single-strand run")
    ap.add_argument("--dir", default="results/zeroshot", type=Path)
    # Same margin as the repeat ablation: both ask whether a standard recipe
    # ingredient is doing anything at this budget.
    ap.add_argument("--margin", type=float, default=0.01)
    a = ap.parse_args()

    rc, norc = pick(a.dir / f"{a.rc}.json"), pick(a.dir / f"{a.norc}.json")
    for name, r in (("RC-averaged  ", rc), ("single strand", norc)):
        print(f"{name}: AUPRC {r['auprc']:.4f} "
              f"[{r['auprc_lo']:.4f}, {r['auprc_hi']:.4f}]   "
              f"AUROC {r['auroc']:.4f}   n {r['n']:,}")

    if rc["n"] != norc["n"]:
        raise SystemExit(f"FATAL: {rc['n']} vs {norc['n']} variants scored; "
                         f"the two runs are not comparable")

    d = rc["auprc"] - norc["auprc"]
    v = verdict(rc["auprc"], norc["auprc"], a.margin,
                rc["auprc_lo"], rc["auprc_hi"])
    print("\n" + report_line("rc-averaging", v, d, a.margin))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
