#!/usr/bin/env python3
"""Score every experiment the same way: val loss, zero-shot AUPRC, throughput.

One script for all six arms, because the alternative is six slightly different
invocations and a comparison nobody trusts. Writes results/experiments.json.

    python scripts/score_runs.py runs/exp-*
    python scripts/score_runs.py runs/exp-* --encoder caduceus --encoder ntv2

--encoder NAME[=CHECKPOINT] adds a pretrained model from dnalm.encoders as an
extra row, zero-shot on the same variants. It has no training log, so its
training-log columns (val, steps, throughput, passes) are NaN.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from dnalm.evaluate import evaluate, zero_shot_llr, phylop_baseline   # noqa: E402
from dnalm.genome import Genome, GenomeConfig                          # noqa: E402
from dnalm.encoders import load_encoder, parse_spec                    # noqa: E402
from dnalm.variants import load                                        # noqa: E402

GENOME_BP = 3.088e9
# Val losses re-measured on 1,024-letter windows (scripts/revalidate.py). A run
# logs val on its own training window, so context-4kb's log (4,096) is not on
# the same ruler as the other arms; when a run is listed here, this wins.
REVALIDATED = Path("results/revalidate_1024.json")


def final_val(run: Path) -> dict:
    """Last val record in the log, plus the throughput over the second half.

    Second half, not the whole run: the first few hundred steps include cudnn
    autotuning and a cold page cache, which drags the mean down and makes a
    healthy run look slower than the pilot it is being checked against.
    """
    recs = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()
            if l.strip()]
    vals = [r for r in recs if "val_loss" in r]
    if REVALIDATED.exists():
        rescored = {r["run"]: r for r in json.loads(REVALIDATED.read_text())}
        if run.name in rescored:
            vals = [rescored[run.name]]
    tput = [r for r in recs if "steps_per_sec" in r]
    t = tput[len(tput) // 2:] or tput
    hours = max((r.get("hours", 0) for r in recs), default=0.0)
    # val_ppl is exp(val_loss), written by pretrain.py. Recomputed here with the
    # same fallback so an older metrics.jsonl without the field still scores.
    return {
        "val_loss": vals[-1]["val_loss"] if vals else float("nan"),
        "val_ppl": (vals[-1].get("val_ppl", math.exp(vals[-1]["val_loss"]))
                    if vals else float("nan")),
        # Bits per base: the unit the genomic-LM literature reports, so our
        # numbers are comparable to published work. Random DNA is 2.0 bits.
        "bits_per_base": (vals[-1]["val_loss"] / math.log(2)) if vals else float("nan"),
        "vs_random": vals[-1].get("vs_random", float("nan")) if vals else float("nan"),
        "steps": recs[-1].get("step", 0) if recs else 0,
        "hours": hours,
        "steps_per_sec": float(np.mean([x["steps_per_sec"] for x in t])) if t else 0.0,
        "letters_seen": (float(np.mean([x["tokens_per_sec"] for x in t]))
                         * 3600 * hours if t else 0.0),
    }


# An encoder scored with --encoder has no training log here: every log-derived
# column is NaN (passes too, since letters_seen is), never a misleading 0.
NO_LOG = dict.fromkeys(["val_loss", "val_ppl", "bits_per_base", "vs_random", "steps",
                        "hours", "steps_per_sec", "letters_seen"], float("nan"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path,
                    help="run directories with ckpt_last.pt + metrics.jsonl "
                         "(default: runs/exp-*)")
    ap.add_argument("--encoder", action="append", default=[], metavar="NAME[=CHECKPOINT]",
                    help="also score a pretrained encoder, e.g. caduceus, "
                         "ntv2=InstaDeepAI/..., dnalm=path/to.pt; repeatable")
    ap.add_argument("--out-prefix", type=Path, default=Path("results/experiments"),
                    help="output path stem for the overall and by-stratum JSON files")
    ap.add_argument("--window", type=int, default=1024,
                    help="scoring window in letters. Keep 1024 for the arm table; "
                         "other values are a side analysis (context-4kb at 4096)")
    args = ap.parse_args()
    runs = args.runs or ([] if args.encoder else sorted(Path("runs").glob("exp-*")))

    # ONE genome, ONE variants table, shared across every arm. Building them
    # per-arm invites a different filter or split per arm, and then the pos_rate
    # column differs between rows and the table is not a comparison. Gate E's
    # load-bearing check is that pos_rate is identical down the column.
    genome = Genome(GenomeConfig(corpus="data/corpus", split="test", window=1024))
    variants = load(split="test")
    print(f"{len(variants):,} test variants, "
          f"pos_rate {variants.label.mean():.3f}\n")

    rows, per_stratum = [], {}
    # Rows every model could actually score. zero_shot_llr NaNs a variant whose
    # ref allele disagrees with the corpus, and evaluate() drops it; phylop_baseline
    # has no such check and would otherwise score one row more, leaving the
    # pos_rate column unequal over a variant no model ever saw.
    usable = None
    # (name, model loader, training-log metrics). Loaders are lazy so only one
    # model sits in memory at a time.
    arms = []
    for run in runs:
        ck = run / "ckpt_last.pt"
        if not ck.exists():
            print(f"  skip {run.name}: no checkpoint")
            continue
        arms.append((run.name.replace("exp-", ""),
                     lambda ck=ck: load_encoder("dnalm", str(ck)),
                     lambda run=run: final_val(run)))
    for spec in args.encoder:
        enc, ckpt = parse_spec(spec)
        arms.append((spec, lambda enc=enc, ckpt=ckpt: load_encoder(enc, ckpt),
                     lambda: dict(NO_LOG)))

    for name, load_model, metrics in arms:
        print(f"-- {name}")

        m = metrics()
        model = load_model()

        # window=1024 for every arm, context-4kb included: this is the SCORING
        # window, and it has to be identical across arms or the comparison is
        # confounded by context length. context-4kb trained at 4096, which is
        # the thing being tested; it is still scored here like everyone else.
        # --window 4096 is the separate question "does this model USE the extra
        # context?": compare a run against itself at 1024, never across arms.
        # Hold letters per batch at 32 x 1024: in eval mode PyTorch's fused
        # encoder builds the full attention matrix, so batch 32 at 4096 asks for
        # 16 GiB per layer and dies on a 40 GB A100 (job 327012). Batch size
        # does not change any variant's score.
        scores = zero_shot_llr(model, genome, variants, window=args.window,
                               batch_size=max(1, 32 * 1024 // args.window))
        ok = ~np.isnan(scores)
        if usable is None:
            usable = ok
        elif not np.array_equal(ok, usable):
            # The mismatch set is a property of genome-vs-variants, both hoisted
            # above, so it cannot legitimately vary by checkpoint.
            raise SystemExit(f"FATAL: {name} skipped a different variant set "
                             f"than earlier arms; the rows are not comparable")
        strata = evaluate(scores, variants)
        allrow = next(r for r in strata if r["stratum"] == "all")
        # Keep every stratum, not just "all". The research question is where we
        # beat phyloP, and phyloP's advantage is concentrated in coding: a single
        # pooled AUPRC averages that away and cannot answer it.
        per_stratum[name] = strata

        row = {"experiment": name, **m,
               "auroc": allrow["auroc"], "auprc": allrow["auprc"],
               "auprc_lo": allrow["auprc_lo"], "auprc_hi": allrow["auprc_hi"],
               "pos_rate": allrow["pos_rate"], "n": allrow["n"],
               "n_pos": allrow["n_pos"],
               "passes": m["letters_seen"] / GENOME_BP}
        rows.append(row)
        del model
        print(f"   val {row['val_loss']:.4f}   AUPRC {row['auprc']:.3f} "
              f"[{row['auprc_lo']:.3f},{row['auprc_hi']:.3f}]   "
              f"AUROC {row['auroc']:.3f}   {row['passes']:.2f} passes")

    # The baseline that beats 40B models, computed once, on the same variants.
    print("\n-- phyloP baseline (the one we expect to lose to)")
    pb_scores = phylop_baseline(variants, genome)
    if usable is not None:
        pb_scores = np.where(usable, pb_scores, np.nan)   # same rows as the models
    pb_strata = evaluate(pb_scores, variants)
    per_stratum["phyloP (baseline)"] = pb_strata
    pb = next(r for r in pb_strata if r["stratum"] == "all")
    rows.append({"experiment": "phyloP (baseline)", "auroc": pb["auroc"],
                 "auprc": pb["auprc"], "auprc_lo": pb["auprc_lo"],
                 "auprc_hi": pb["auprc_hi"], "pos_rate": pb["pos_rate"],
                 "n": pb["n"], "n_pos": pb["n_pos"], "val_loss": float("nan"),
                 "val_ppl": float("nan")})
    print(f"   AUPRC {pb['auprc']:.3f}   AUROC {pb['auroc']:.3f}")

    # pos_rate must be identical down the column. It is invisible in the AUPRC
    # column, so it gets its own assertion rather than a line in a checklist.
    rates = {r["experiment"]: round(float(r["pos_rate"]), 6) for r in rows}
    if len(set(rates.values())) > 1:
        print("\nFATAL: pos_rate differs between rows, so these are not "
              "comparable:", flush=True)
        for k, v in rates.items():
            print(f"    {k:<24} {v}")
        raise SystemExit(1)

    overall_path = args.out_prefix.with_name(f"{args.out_prefix.name}.json")
    strata_path = args.out_prefix.with_name(f"{args.out_prefix.name}_by_stratum.json")
    overall_path.parent.mkdir(parents=True, exist_ok=True)
    overall_path.write_text(json.dumps(rows, indent=2))
    strata_path.write_text(json.dumps(per_stratum, indent=2))

    df = pd.DataFrame(rows)
    cols = ["experiment", "hours", "passes", "val_loss", "val_ppl",
            "bits_per_base", "vs_random", "auroc", "auprc",
            "auprc_lo", "auprc_hi", "pos_rate", "n", "n_pos"]
    print("\n" + df.reindex(columns=cols).to_string(index=False,
                                                    float_format="%.3f"))
    # Per-stratum table: where the arms actually differ from phyloP.
    print("\n== AUPRC by consequence ==")
    sdf = pd.DataFrame([
        {"experiment": k, **{r["stratum"]: r["auprc"] for r in v}}
        for k, v in per_stratum.items()])
    print(sdf.to_string(index=False, float_format="%.3f"))

    print(f"\nwrote {overall_path} and {strata_path}")


if __name__ == "__main__":
    main()
