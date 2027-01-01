"""Zero-shot LLR scoring + stratified metrics. Implements evaluate()."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

from .genome import (Genome, GenomeConfig, MASK_TOKEN, RC_PROFILE_CHANNELS,
                     reverse_complement)
from .msa import blind_reference_rows

BASE_ID = {"A": 0, "C": 1, "G": 2, "T": 3}


@torch.no_grad()
def zero_shot_llr(model, genome: Genome, variants: pd.DataFrame,
                  window: int = 1024, batch_size: int = 32,
                  average_rc: bool = True, device: str | None = None) -> np.ndarray:
    """LLR = log P(alt) - log P(ref) at the variant position.

    Very negative => "the patient's letter does not belong there" => suspicious.
    We return -LLR so that HIGHER = more pathogenic, which is what the metrics
    expect.

    Every one of our five reference papers averages both strands at test time.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(device)
    half = window // 2
    out = np.full(len(variants), np.nan, dtype=np.float64)
    # The msa-input arm also reads the alignment, and its reference row has to
    # be blinded exactly as training blinds it. A mismatch between the two is
    # the classic train/test skew: trains beautifully, scores at chance.
    use_msa = getattr(genome, "msa", None) is not None

    for lo in range(0, len(variants), batch_size):
        chunk = variants.iloc[lo:lo + batch_size]
        seqs, refs, alts, ok, profs = [], [], [], [], []
        for _, v in chunk.iterrows():
            # ClinVar pos is 1-based; our arrays are 0-based.
            p0 = int(v.pos) - 1
            start = p0 - half
            t = genome.fetch(v.chrom, start, start + window).copy()
            if use_msa:
                profs.append(genome.msa.profile(v.chrom, start, start + window))
            if t[half] % 6 != BASE_ID.get(v.ref, -1):
                ok.append(False)       # reference mismatch: wrong build, or an
                seqs.append(t); refs.append(0); alts.append(0)   # indel slipped in
                continue
            t[half] = MASK_TOKEN       # mask the variant position, then ask
            seqs.append(t)
            refs.append(BASE_ID[v.ref]); alts.append(BASE_ID[v.alt])
            ok.append(True)

        # caduceus and ntv2 take tokens only, so the kwarg is passed only when
        # there is a profile to pass.
        kw, rc_kw = {}, {}
        if use_msa:
            chroms = {str(c) for c in chunk.chrom}
            if len(chroms) > 1:
                raise ValueError(f"batch spans {sorted(chroms)}; the species "
                                 f"count is per chromosome")
            n_sp = genome.msa.n_species(chroms.pop())
            pr = np.stack(profs)
            blind_reference_rows(pr, half, n_sp, np.asarray(refs))
            kw["profile"] = torch.from_numpy(pr).to(device)

        x = torch.from_numpy(np.stack(seqs)).to(device)
        logp = torch.log_softmax(
            model.logits(x, **kw).float(), dim=-1)[:, half, :]
        if average_rc:
            xrc = torch.from_numpy(
                reverse_complement(np.stack(seqs))).to(device)
            if use_msa:
                # Same reversal as the sampler's augmentation: reverse the
                # positions and complement the four base channels.
                rc_kw["profile"] = torch.from_numpy(
                    pr[:, ::-1][:, :, RC_PROFILE_CHANNELS].copy()).to(device)
            # Reversal sends index i to (window - 1 - i), so the variant stays
            # at `half` only when the window is odd. Reusing `half` here scores
            # the neighbouring base on the reverse strand, which degrades every
            # RC-averaged score without raising anything.
            rc_pos = window - 1 - half
            lrc = torch.log_softmax(
                model.logits(xrc, **rc_kw).float(), dim=-1)[:, rc_pos, :]
            # The complement swaps A<->T (0<->3) and C<->G (1<->2), so reindex
            # before averaging.
            logp = (logp + lrc[:, [3, 2, 1, 0]]) / 2

        r = torch.tensor(refs, device=device)
        a = torch.tensor(alts, device=device)
        idx = torch.arange(len(chunk), device=device)
        llr = (logp[idx, a] - logp[idx, r]).cpu().numpy()
        out[lo:lo + len(chunk)] = np.where(ok, -llr, np.nan)

    n_bad = int(np.isnan(out).sum())
    if n_bad:
        print(f"WARNING: {n_bad}/{len(out)} variants skipped on reference mismatch")
    return out


def _boot_ci(y, s, fn, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:       # a bootstrap sample can be all-one-class
            continue
        vals.append(fn(y[i], s[i]))
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def evaluate(scores, variants: pd.DataFrame, *, n_boot: int = 1000,
             strata: str = "consequence", min_n: int = 30) -> list[dict]:
    """Stratified metrics, one row per stratum plus 'all'.

    Never returns a bare global number: every AUPRC is reported with its
    pos_rate, since an AUPRC of 0.18 can be strong when positives are rare.
    """
    df = variants.assign(score=np.asarray(scores, dtype=float)).dropna(subset=["score"])
    rows = []
    groups = [("all", df)] + [(str(k), g) for k, g in df.groupby(strata)]
    for name, g in groups:
        y, s = g.label.to_numpy(), g.score.to_numpy()
        if len(g) < min_n or len(np.unique(y)) < 2:
            rows.append({"stratum": name, "n": len(g), "n_pos": int(y.sum()),
                         "pos_rate": float(y.mean()) if len(y) else float("nan"),
                         "auroc": float("nan"), "auprc": float("nan"),
                         "auroc_lo": float("nan"), "auroc_hi": float("nan"),
                         "auprc_lo": float("nan"), "auprc_hi": float("nan"),
                         "note": "too few / single class"})
            continue
        lo_roc, hi_roc = _boot_ci(y, s, roc_auc_score, n_boot)
        lo_pr, hi_pr = _boot_ci(y, s, average_prec := average_precision_score, n_boot)
        rows.append({
            "stratum": name, "n": len(g), "n_pos": int(y.sum()),
            "pos_rate": float(y.mean()),
            "auroc": float(roc_auc_score(y, s)),
            "auprc": float(average_prec(y, s)),
            "auroc_lo": lo_roc, "auroc_hi": hi_roc,
            "auprc_lo": lo_pr, "auprc_hi": hi_pr,
        })
    return rows


def format_table(rows: list[dict]) -> str:
    """The table as it goes in the paper. AUPRC always next to pos_rate."""
    hdr = (f"{'stratum':<14}{'n':>8}{'pos_rate':>10}"
           f"{'AUROC [95% CI]':>24}{'AUPRC [95% CI]':>24}")
    out = [hdr, "-" * len(hdr)]
    for r in rows:
        if r.get("note"):
            out.append(f"{r['stratum']:<14}{r['n']:>8}{r['pos_rate']:>10.3f}"
                       f"{'  - ' + r['note']:>24}")
            continue
        out.append(
            f"{r['stratum']:<14}{r['n']:>8}{r['pos_rate']:>10.3f}"
            f"{r['auroc']:>13.3f} [{r['auroc_lo']:.3f},{r['auroc_hi']:.3f}]"
            f"{r['auprc']:>13.3f} [{r['auprc_lo']:.3f},{r['auprc_hi']:.3f}]")
    return "\n".join(out)


def phylop_baseline(variants: pd.DataFrame, genome: Genome) -> np.ndarray:
    """The 20-year-old statistic we expect to lose to on non-coding.

    Run it. A paper that predicted this up front and then measured it is worth
    more than one that was surprised by it at the end.
    """
    out = np.full(len(variants), np.nan, dtype=np.float64)
    bw = genome.conservation._handles()["phylop"]
    # Positional, not label-based: callers pass sliced frames (df[df.split=="test"])
    # whose index labels are no longer 0..n-1, and out[] is positional.
    pos_of = np.arange(len(variants))
    for chrom, grp in variants.groupby("chrom", sort=False):
        idx = pos_of[variants["chrom"].to_numpy() == chrom]
        positions = grp["pos"].to_numpy(dtype=np.int64) - 1
        vals = np.empty(len(positions), dtype=np.float64)
        for j, p in enumerate(positions):
            try:
                v = bw.values(str(chrom), int(p), int(p) + 1, numpy=True)[0]
                vals[j] = 0.0 if np.isnan(v) else float(v)
            except RuntimeError:
                vals[j] = 0.0
        out[idx] = vals
    return out
