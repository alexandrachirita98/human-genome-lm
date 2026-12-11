#!/usr/bin/env python3
"""Read a run's metrics.jsonl and turn steps/sec into the numbers that decide
the main run: genome passes in 24 hours.

Skips the first half of the log on purpose: warmup, cudnn autotune and the first
bigWig open all land in the first few hundred steps and all three are one-off
costs that make an honest run look slow.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

GENOME_BP = 3.088e9

def report(run: str) -> dict:
    recs = [json.loads(l) for l in (Path(run) / "metrics.jsonl").read_text().splitlines()
            if '"steps_per_sec"' in l]
    if not recs:
        raise SystemExit(f"{run}: no throughput records, did the run start?")
    r = recs[len(recs) // 2:]        # second half only
    sps = sum(x["steps_per_sec"] for x in r) / len(r)
    tps = sum(x["tokens_per_sec"] for x in r) / len(r)
    out = {
        "run": run,
        "steps_per_sec": sps,
        "mtokens_per_sec": tps / 1e6,
        "steps_per_hour": sps * 3600,
        "passes_per_24h": tps * 86400 / GENOME_BP,
        "passes_per_3h": tps * 10800 / GENOME_BP,
    }
    print(f"{run}")
    print(f"  {sps:7.2f} steps/s   {tps/1e6:6.2f} M letters/s")
    print(f"  24 h → {sps*86400:11,.0f} steps   {out['passes_per_24h']:5.2f} genome passes")
    print(f"   3 h → {sps*10800:11,.0f} steps   {out['passes_per_3h']:5.2f} genome passes")
    return out

if __name__ == "__main__":
    runs = sys.argv[1:] or ["runs/gpu-probe"]
    rows = [report(r) for r in runs]
    if len(rows) > 1:
        print("\n" + f"{'run':<28}{'steps/s':>10}{'M let/s':>10}{'passes/24h':>12}")
        print("-" * 60)
        for x in rows:
            print(f"{x['run']:<28}{x['steps_per_sec']:>10.2f}"
                  f"{x['mtokens_per_sec']:>10.2f}{x['passes_per_24h']:>12.2f}")
