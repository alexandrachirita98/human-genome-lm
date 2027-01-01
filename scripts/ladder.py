#!/usr/bin/env python3
"""Build the stage-3 ladder table from results/experiments.json.

One script, so the table in the report and the table in the terminal cannot
drift apart. Comparators and margins come from dnalm.experiments, which keeps
the scientific settings in one place.

    python scripts/ladder.py                      # markdown to stdout
    python scripts/ladder.py --json results/ladder.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from dnalm.experiments import EXPERIMENTS            # noqa: E402
from dnalm.equivalence import verdict, report_line   # noqa: E402

# Bottom to top. Names must match the `name` field in dnalm.experiments.
RUNGS = ["baseline", "conservation", "repeat-ablation",
         "conserved-windows", "msa-input"]
REFERENCE = "phyloP (baseline)"


def build(rows: dict, specs: dict) -> list[dict]:
    out = []
    for name in RUNGS:
        r, spec = rows.get(name), specs.get(name)
        if r is None:
            out.append({"rung": name, "status": "not run"})
            continue
        # The baseline is the floor, so it has no comparator of its own even
        # though compare_to defaults to itself.
        ref_name = spec.compare_to if spec and spec.compare_to != name else None
        ref = rows.get(ref_name) if ref_name else None
        rec = {
            "rung": name,
            "compare_to": ref_name,
            "val_loss": r.get("val_loss"),
            "auprc": r.get("auprc"),
            "auprc_lo": r.get("auprc_lo"),
            "auprc_hi": r.get("auprc_hi"),
        }
        if ref and spec and spec.equivalence_margin is not None:
            d = r["auprc"] - ref["auprc"]
            v = verdict(r["auprc"], ref["auprc"], spec.equivalence_margin,
                        r["auprc_lo"], r["auprc_hi"])
            rec["diff"] = d
            rec["verdict"] = v
            rec["line"] = report_line(name, v, d, spec.equivalence_margin)
        elif ref:
            # No margin declared, so the difference is reportable but the
            # verdict is not: a null here was never pre-registered as a result.
            rec["diff"] = r["auprc"] - ref["auprc"]
        out.append(rec)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default="results/experiments.json")
    ap.add_argument("--json", help="also write the table as JSON")
    a = ap.parse_args()

    rows = {r["experiment"]: r for r in json.loads(Path(a.scores).read_text())}
    out = build(rows, {e.name: e for e in EXPERIMENTS})

    print("| Rung | vs | val loss | AUPRC | diff | verdict |")
    print("| :-- | :-- | --: | --: | --: | :-- |")
    for rec in out:
        if rec.get("status") == "not run":
            print(f"| {rec['rung']} | - | - | - | - | not run |")
            continue
        d = f"{rec['diff']:+.4f}" if "diff" in rec else "-"
        print(f"| {rec['rung']} | {rec.get('compare_to') or '-'} "
              f"| {rec['val_loss']:.4f} | {rec['auprc']:.4f} | {d} "
              f"| {rec.get('verdict','-')} |")
    if REFERENCE in rows:
        print(f"| {REFERENCE} | - | - | {rows[REFERENCE]['auprc']:.4f} | - | - |")

    for rec in out:
        if "line" in rec:
            print(f"\n{rec['line']}")

    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
