#!/usr/bin/env python3
"""Generate publication-ready diagnostic & evaluation plots for Stage 1 and Stage 2.

Reads:
  - results/experiment/*/metrics.jsonl     (Stage 1 pre-training curves)
  - results/experiments.json               (Stage 1 zero-shot ClinVar summary)
  - results/experiments_by_stratum.json    (Stage 1 per-consequence breakdown)
  - results/zeroshot/                    (Public-checkpoint zero-shot scores)
  - results/pilot_throughput.json          (A100 pilot throughput & pass budget)
  - results/finetune/*.json                (Stage 2 supervised fine-tuning runs)

Writes PNG (and optional PDF) figures to results/plots/.

Usage:
    python scripts/plot_results.py
    python scripts/plot_results.py --pdf --out results/plots
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


ARM_PALETTE = {
    "baseline": "#2563eb",
    "context-4kb": "#0891b2",
    "conservation": "#059669",
    "conserved-windows": "#d97706",
    "no-rc": "#7c3aed",
    "repeat-ablation": "#dc2626",
    "phyloP (baseline)": "#374151",
    "random": "#6b7280",
    "ntv2": "#0284c7",
    "caduceus": "#059669",
    "dnalm": "#e11d48",
}

ARM_LABELS = {
    "baseline": "Baseline (DnaLM)",
    "context-4kb": "4 kb Pre-training Context",
    "conservation": "Conservation-Weighted",
    "conserved-windows": "Conserved Windows",
    "no-rc": "No Reverse-Complement",
    "repeat-ablation": "No Repeat Downweight",
    "phyloP (baseline)": "phyloP (470-way Baseline)",
    "random": "Random Init",
    "ntv2": "NTv2-50M",
    "caduceus": "Caduceus-Ph",
    "dnalm": "DnaLM (Pre-trained)",
}


def _style_mpl() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.fontsize": 8.5,
    })


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str, also_pdf: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    fig.savefig(png_path, bbox_inches="tight")
    print(f"wrote {png_path}")
    if also_pdf:
        pdf_path = out_dir / f"{stem}.pdf"
        fig.savefig(pdf_path, bbox_inches="tight")
        print(f"wrote {pdf_path}")
    plt.close(fig)


def _ema(values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    if len(values) == 0:
        return values
    out = np.empty_like(values, dtype=float)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def plot_stage1_training_curves(exp_root: Path, out_dir: Path, also_pdf: bool) -> bool:
    candidates = [exp_root, Path("runs")]
    run_dirs = []
    for root in candidates:
        if root.exists():
            run_dirs.extend(
                p for p in root.iterdir()
                if p.is_dir() and (p / "metrics.jsonl").exists()
            )
    run_dirs = sorted(run_dirs, key=lambda p: p.name)
    if not run_dirs:
        return False

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax_train, ax_val, ax_bpb, ax_lr = axes.flat

    for run_dir in run_dirs:
        name = run_dir.name.removeprefix("exp-")
        color = ARM_PALETTE.get(name, None)
        label = ARM_LABELS.get(name, name)
        recs = [
            json.loads(line)
            for line in (run_dir / "metrics.jsonl").read_text().splitlines()
            if line.strip()
        ]
        if not recs:
            continue

        train_recs = [r for r in recs if "loss" in r and "val_loss" not in r]
        if not train_recs:
            train_recs = [r for r in recs if "train_loss" in r]
        val_recs = [r for r in recs if "val_loss" in r]
        lr_recs = [r for r in recs if "lr" in r]

        if train_recs:
            loss_key = "loss" if "loss" in train_recs[0] else "train_loss"
            steps = np.array([r["step"] for r in train_recs], dtype=float)
            losses = np.array([r[loss_key] for r in train_recs], dtype=float)
            ax_train.plot(steps, losses, color=color, alpha=0.15, linewidth=0.8)
            ax_train.plot(steps, _ema(losses, alpha=0.04), color=color, linewidth=1.8, label=label)

        if val_recs:
            v_steps = np.array([r["step"] for r in val_recs], dtype=float)
            v_loss = np.array([r["val_loss"] for r in val_recs], dtype=float)
            v_bpb = v_loss / math.log(2.0)
            ax_val.plot(v_steps, v_loss, marker="o", markersize=3, color=color, linewidth=1.8, label=label)
            ax_bpb.plot(v_steps, v_bpb, marker="o", markersize=3, color=color, linewidth=1.8, label=label)

        if lr_recs:
            l_steps = np.array([r["step"] for r in lr_recs], dtype=float)
            lrs = np.array([r["lr"] for r in lr_recs], dtype=float)
            ax_lr.plot(l_steps, lrs, color=color, linewidth=1.6, label=label)

    ax_train.set_title("Stage 1: Training Masked-LM Loss (EMA Smoothed)")
    ax_train.set_xlabel("Training Step")
    ax_train.set_ylabel("Cross-Entropy Loss")
    ax_train.legend(loc="upper right")

    ax_val.set_title("Stage 1: Held-Out Validation Loss (chr21)")
    ax_val.set_xlabel("Training Step")
    ax_val.set_ylabel("Validation Loss")
    ax_val.legend(loc="upper right")

    ax_bpb.axhline(2.0, color="#6b7280", linestyle=":", linewidth=1.3, label="Uniform Random DNA (2.0 bits)")
    ax_bpb.set_title("Stage 1: Validation Bits per Base (Lower is Better)")
    ax_bpb.set_xlabel("Training Step")
    ax_bpb.set_ylabel("Bits per Base")
    ax_bpb.legend(loc="upper right")

    ax_lr.set_title("Stage 1: Cosine Learning Rate Schedule")
    ax_lr.set_xlabel("Training Step")
    ax_lr.set_ylabel("Learning Rate")
    ax_lr.ticklabel_format(axis="y", style="sci", scilimits=(-4, -4))

    fig.suptitle("Stage 1 Masked-DNA Pre-Training Dynamics (2.5h Compute-Matched Ablations)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_fig(fig, out_dir, "01_stage1_training_curves", also_pdf=also_pdf)
    return True


def plot_stage1_zeroshot_summary(exp_json: Path, out_dir: Path, also_pdf: bool) -> bool:
    if not exp_json.exists():
        return False
    rows = json.loads(exp_json.read_text())
    for encoder, filename in (("caduceus", "caduceus.json"), ("ntv2", "ntv2-50m.json")):
        path = exp_json.parent / "zeroshot" / filename
        if path.is_file() and not any(row["experiment"] == encoder for row in rows):
            rows.extend(row for row in json.loads(path.read_text())
                        if row["experiment"] == encoder)
    df = pd.DataFrame(rows)
    if df.empty:
        return False

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    ax_auprc, ax_auroc, ax_bpb = axes

    labels = [ARM_LABELS.get(e, e) for e in df["experiment"]]
    colors = [ARM_PALETTE.get(e, "#4b5563") for e in df["experiment"]]
    y_pos = np.arange(len(df))

    # 1. Zero-shot AUPRC with 95% bootstrap CI
    auprc = df["auprc"].to_numpy(dtype=float)
    err_lo = np.maximum(0.0, auprc - df["auprc_lo"].to_numpy(dtype=float))
    err_hi = np.maximum(0.0, df["auprc_hi"].to_numpy(dtype=float) - auprc)
    ax_auprc.barh(y_pos, auprc, xerr=[err_lo, err_hi], color=colors, alpha=0.9, capsize=3, height=0.62)
    pos_rate = float(df["pos_rate"].iloc[0])
    ax_auprc.axvline(pos_rate, color="#9ca3af", linestyle="--", linewidth=1.2, label=f"Random Chance ({pos_rate:.3f})")
    for i, val in enumerate(auprc):
        ax_auprc.text(val + err_hi[i] + 0.012, i, f"{val:.3f}", va="center", fontsize=8.5, fontweight="bold")
    ax_auprc.set_yticks(y_pos)
    ax_auprc.set_yticklabels(labels)
    ax_auprc.invert_yaxis()
    ax_auprc.set_xlim(0, max(auprc + err_hi) * 1.18)
    ax_auprc.set_xlabel("Test AUPRC (95% CI)")
    ax_auprc.set_title("Zero-Shot ClinVar AUPRC")
    ax_auprc.legend(loc="lower right")

    # 2. Zero-shot AUROC
    auroc = df["auroc"].to_numpy(dtype=float)
    ax_auroc.barh(y_pos, auroc, color=colors, alpha=0.9, height=0.62)
    ax_auroc.axvline(0.5, color="#9ca3af", linestyle="--", linewidth=1.2, label="Random Chance (0.500)")
    for i, val in enumerate(auroc):
        ax_auroc.text(val + 0.015, i, f"{val:.3f}", va="center", fontsize=8.5, fontweight="bold")
    ax_auroc.set_yticks(y_pos)
    ax_auroc.set_yticklabels([])
    ax_auroc.invert_yaxis()
    ax_auroc.set_xlim(0, 1.05)
    ax_auroc.set_xlabel("Test AUROC")
    ax_auroc.set_title("Zero-Shot ClinVar AUROC")
    ax_auroc.legend(loc="lower right")

    # 3. Validation Bits-per-Base (neural models only)
    lm_df = df[df["bits_per_base"].notna()].copy()
    lm_y = np.arange(len(lm_df))
    lm_bpb = lm_df["bits_per_base"].to_numpy(dtype=float)
    lm_colors = [ARM_PALETTE.get(e, "#4b5563") for e in lm_df["experiment"]]
    lm_labels = [ARM_LABELS.get(e, e) for e in lm_df["experiment"]]
    ax_bpb.barh(lm_y, lm_bpb, color=lm_colors, alpha=0.9, height=0.55)
    ax_bpb.axvline(2.0, color="#9ca3af", linestyle="--", linewidth=1.2, label="Random DNA (2.000)")
    for i, val in enumerate(lm_bpb):
        ax_bpb.text(val + 0.02, i, f"{val:.3f}", va="center", fontsize=8.5, fontweight="bold")
    ax_bpb.set_yticks(lm_y)
    ax_bpb.set_yticklabels(lm_labels)
    ax_bpb.invert_yaxis()
    ax_bpb.set_xlim(0, 2.25)
    ax_bpb.set_xlabel("Validation Bits per Base")
    ax_bpb.set_title("Language Modeling Compression")
    ax_bpb.legend(loc="lower right")

    fig.suptitle(f"Stage 1 Zero-Shot Variant Scoring on ClinVar Test Set (n = {int(df['n'].iloc[0]):,})", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, out_dir, "02_stage1_zeroshot_comparison", also_pdf=also_pdf)
    return True


def plot_stage1_per_stratum(stratum_json: Path, out_dir: Path, also_pdf: bool) -> bool:
    if not stratum_json.exists():
        return False
    raw = json.loads(stratum_json.read_text())
    if not raw:
        return False

    for encoder, filename in (("caduceus", "caduceus_by_stratum.json"),
                              ("ntv2", "ntv2-50m_by_stratum.json")):
        path = stratum_json.parent / "zeroshot" / filename
        if path.is_file() and encoder not in raw:
            raw[encoder] = json.loads(path.read_text())[encoder]

    strata_order = ["all", "missense", "splice", "intronic", "nonsense", "other"]
    models = list(raw.keys())

    auprc_mat = np.full((len(models), len(strata_order)), np.nan)
    auroc_mat = np.full((len(models), len(strata_order)), np.nan)
    counts = {}

    for m_idx, m_name in enumerate(models):
        by_s = {r["stratum"]: r for r in raw[m_name]}
        for s_idx, s_name in enumerate(strata_order):
            if s_name in by_s:
                auprc_mat[m_idx, s_idx] = by_s[s_name]["auprc"]
                auroc_mat[m_idx, s_idx] = by_s[s_name]["auroc"]
                counts[s_name] = (by_s[s_name]["n"], by_s[s_name]["n_pos"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    x_labels = [
        f"{s}\n(n={counts[s][0]:,}, pos={counts[s][1]:,})" if s in counts else s
        for s in strata_order
    ]
    y_labels = [ARM_LABELS.get(m, m) for m in models]

    for ax, mat, title in [
        (axes[0], auprc_mat, "Zero-Shot AUPRC by Variant Consequence"),
        (axes[1], auroc_mat, "Zero-Shot AUROC by Variant Consequence"),
    ]:
        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
        ax.set_xticks(np.arange(len(strata_order)))
        ax.set_xticklabels(x_labels, fontsize=8.5)
        ax.set_yticks(np.arange(len(models)))
        ax.set_yticklabels(y_labels)
        ax.grid(False)
        ax.set_title(title)

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                if np.isfinite(val):
                    txt_color = "white" if val > 0.58 else "#111827"
                    ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)

    fig.suptitle("Per-Class Variant Pathogenicity Breakdown (Coding vs. Non-Coding Strata)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, out_dir, "03_stage1_per_stratum_heatmap", also_pdf=also_pdf)
    return True


def plot_pilot_scaling(pilot_json: Path, out_dir: Path, also_pdf: bool) -> bool:
    if not pilot_json.exists():
        return False
    df = pd.DataFrame(json.loads(pilot_json.read_text()))
    if df.empty:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax_tput, ax_pass = axes
    x = np.arange(len(df))
    labels = [f"{m:.1f}M params" for m in df["params_m"]]
    bar_colors = ["#60a5fa", "#2563eb", "#93c5fd"]

    bars1 = ax_tput.bar(x, df["steps_per_sec"], color=bar_colors, width=0.52)
    for b, val in zip(bars1, df["steps_per_sec"]):
        ax_tput.text(b.get_x() + b.get_width() / 2, val + 0.15, f"{val:.2f} step/s", ha="center", fontsize=9, fontweight="bold")
    ax_tput.set_xticks(x)
    ax_tput.set_xticklabels(labels)
    ax_tput.set_ylim(0, max(df["steps_per_sec"]) * 1.22)
    ax_tput.set_ylabel("Training Throughput (steps / sec)")
    ax_tput.set_title("A100-PCIE-40GB Pilot Throughput")

    bars2 = ax_pass.bar(x, df["passes_per_24h"], color=bar_colors, width=0.52)
    ax_pass.axhline(5.0, color="#dc2626", linestyle="--", linewidth=1.4, label="Minimum Convergence Floor (5.0 passes)")
    for b, val in zip(bars2, df["passes_per_24h"]):
        ax_pass.text(b.get_x() + b.get_width() / 2, val + 0.25, f"{val:.2f}x", ha="center", fontsize=9, fontweight="bold")
    ax_pass.set_xticks(x)
    ax_pass.set_xticklabels(labels)
    ax_pass.set_ylim(0, max(df["passes_per_24h"]) * 1.2)
    ax_pass.set_ylabel("Full Human Genome Passes in 24h")
    ax_pass.set_title("24-Hour Compute Budget Capacity")
    ax_pass.legend(loc="upper right")

    fig.suptitle("Architecture Scaling Pilot: Selecting the 32.5M-Parameter Configuration", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, out_dir, "04_pilot_scaling_tradeoff", also_pdf=also_pdf)
    return True


def plot_stage2_finetune(ft_dir: Path, out_dir: Path, also_pdf: bool) -> bool:
    if not ft_dir.exists():
        return False
    files = sorted(ft_dir.glob("*.json"))
    if not files:
        return False

    frames = []
    for f in files:
        try:
            data = json.loads(f.read_text())
            if isinstance(data, list) and data:
                frames.append(pd.DataFrame(data))
        except Exception:
            continue
    if not frames:
        return False

    df = pd.concat(frames, ignore_index=True)
    clinvar = df[df["benchmark"] == "clinvar_test"].copy()
    if clinvar.empty:
        return False

    # 1. Cross-arm comparison at label_frac == 1.0 (stratum == "all")
    full_all = clinvar[(clinvar["stratum"] == "all") & (np.isclose(clinvar["label_frac"], 1.0))].copy()
    if not full_all.empty:
        full_all["arm_mode"] = full_all["arm"] + " (" + full_all["mode"] + ")"
        agg = (
            full_all.groupby(["arm", "mode", "arm_mode"], as_index=False)
            .agg(
                auprc_mean=("auprc", "mean"),
                auprc_std=("auprc", "std"),
                auroc_mean=("auroc", "mean"),
                auroc_std=("auroc", "std"),
                pos_rate=("pos_rate", "first"),
            )
            .fillna(0.0)
        )

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        y = np.arange(len(agg))
        colors = [ARM_PALETTE.get(a, "#2563eb") for a in agg["arm"]]
        labels = [f"{ARM_LABELS.get(a, a)} [{m}]" for a, m in zip(agg["arm"], agg["mode"])]

        axes[0].barh(y, agg["auprc_mean"], xerr=agg["auprc_std"], color=colors, capsize=3, height=0.58)
        axes[0].axvline(float(agg["pos_rate"].iloc[0]), color="#9ca3af", linestyle="--", label="Chance")
        for i, (m, s) in enumerate(zip(agg["auprc_mean"], agg["auprc_std"])):
            axes[0].text(m + s + 0.015, i, f"{m:.3f}±{s:.3f}", va="center", fontsize=8.5, fontweight="bold")
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(labels)
        axes[0].invert_yaxis()
        axes[0].set_xlim(0, min(1.05, max(agg["auprc_mean"] + agg["auprc_std"]) * 1.25))
        axes[0].set_xlabel("Test AUPRC (mean ± std across seeds)")
        axes[0].set_title("Stage 2 Supervised Test AUPRC")

        axes[1].barh(y, agg["auroc_mean"], xerr=agg["auroc_std"], color=colors, capsize=3, height=0.58)
        axes[1].axvline(0.5, color="#9ca3af", linestyle="--", label="Chance")
        for i, (m, s) in enumerate(zip(agg["auroc_mean"], agg["auroc_std"])):
            axes[1].text(m + s + 0.015, i, f"{m:.3f}±{s:.3f}", va="center", fontsize=8.5, fontweight="bold")
        axes[1].set_yticks(y)
        axes[1].set_yticklabels([])
        axes[1].invert_yaxis()
        axes[1].set_xlim(0, 1.08)
        axes[1].set_xlabel("Test AUROC (mean ± std across seeds)")
        axes[1].set_title("Stage 2 Supervised Test AUROC")

        fig.suptitle("Stage 2 ClinVar Pathogenicity Classification", fontsize=13, fontweight="bold", y=1.02)
        fig.tight_layout()
        _save_fig(fig, out_dir, "05_stage2_finetune_comparison", also_pdf=also_pdf)

        # Per-stratum grouped bar chart for Stage 2
        strata_df = clinvar[np.isclose(clinvar["label_frac"], 1.0)].copy()
        strata_order = [s for s in ["all", "missense", "splice", "intronic", "nonsense", "other"] if s in set(strata_df["stratum"])]
        if len(strata_order) > 1:
            strata_df["arm_mode"] = strata_df["arm"] + " (" + strata_df["mode"] + ")"
            piv = strata_df.groupby(["arm_mode", "arm", "stratum"], as_index=False)["auprc"].mean()
            groups = piv[["arm_mode", "arm"]].drop_duplicates().to_dict("records")
            fig_s, ax_s = plt.subplots(figsize=(12, 4.8))
            x = np.arange(len(strata_order))
            width = 0.8 / max(1, len(groups))
            for g_idx, g in enumerate(groups):
                sub = piv[piv["arm_mode"] == g["arm_mode"]].set_index("stratum")
                vals = [float(sub.loc[s, "auprc"]) if s in sub.index else 0.0 for s in strata_order]
                offset = (g_idx - (len(groups) - 1) / 2.0) * width
                ax_s.bar(x + offset, vals, width=width * 0.92, color=ARM_PALETTE.get(g["arm"], None), label=g["arm_mode"])
            ax_s.set_xticks(x)
            ax_s.set_xticklabels(strata_order)
            ax_s.set_ylabel("Test AUPRC")
            ax_s.set_title("Stage 2 Supervised Test AUPRC by Variant Consequence")
            ax_s.legend(loc="upper right")
            fig_s.tight_layout()
            _save_fig(fig_s, out_dir, "06_stage2_per_stratum", also_pdf=also_pdf)

    # 2. Sample efficiency curve if multiple label_frac values exist
    frac_all = clinvar[clinvar["stratum"] == "all"].copy()
    if frac_all["label_frac"].nunique() > 1:
        f_agg = (
            frac_all.groupby(["arm", "mode", "label_frac"], as_index=False)
            .agg(auprc_mean=("auprc", "mean"), auprc_std=("auprc", "std"))
            .fillna(0.0)
        )
        fig_f, ax_f = plt.subplots(figsize=(8.5, 4.8))
        for (arm, mode), grp in f_agg.groupby(["arm", "mode"]):
            grp = grp.sort_values("label_frac")
            c = ARM_PALETTE.get(arm, None)
            lbl = f"{ARM_LABELS.get(arm, arm)} [{mode}]"
            x_pct = grp["label_frac"] * 100.0
            ax_f.errorbar(x_pct, grp["auprc_mean"], yerr=grp["auprc_std"], marker="o", capsize=3, linewidth=1.8, color=c, label=lbl)
        ax_f.set_xlabel("Training Labels Used (%)")
        ax_f.set_ylabel("Test AUPRC (mean ± std)")
        ax_f.set_title("Sample Efficiency Across Training Label Fractions")
        ax_f.legend(loc="lower right")
        fig_f.tight_layout()
        _save_fig(fig_f, out_dir, "07_stage2_sample_efficiency", also_pdf=also_pdf)

    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default="results/plots")
    ap.add_argument("--pdf", action="store_true", help="also save vector PDF copies for LaTeX/Overleaf")
    args = ap.parse_args()

    _style_mpl()
    res = Path(args.results_dir)
    out = Path(args.out)

    ran_any = False
    ran_any |= plot_stage1_training_curves(res / "experiment", out, args.pdf)
    ran_any |= plot_stage1_zeroshot_summary(res / "experiments.json", out, args.pdf)
    ran_any |= plot_stage1_per_stratum(res / "experiments_by_stratum.json", out, args.pdf)
    ran_any |= plot_pilot_scaling(res / "pilot_throughput.json", out, args.pdf)
    ran_any |= plot_stage2_finetune(res / "finetune", out, args.pdf)

    if not ran_any:
        raise SystemExit(f"No result artifacts found under {res}")
    print(f"\nDone! Figures saved in {out.resolve()}")


if __name__ == "__main__":
    main()