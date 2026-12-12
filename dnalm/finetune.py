#!/usr/bin/env python3
"""Stage 2: the diagnosis head, and THE TABLE.

Architecture:

   ref seq -> body -> mean-pool 128-256 bp CENTRED on the variant -> vec_ref
   alt seq -> body -> (same weights, same pooling)                -> vec_alt
                      concat [vec_ref ; vec_alt]  ->  MLP  ->  P(pathogenic)

Concatenate, don't subtract: Caduceus found it better to hand the head both
vectors and let it learn which comparison matters.

Three arms, differing ONLY in where the body's weights came from:
   A) random init        the floor
   B) public checkpoint  what a real pre-training budget buys
   C) ours               the 24h run
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .evaluate import BASE_ID, evaluate, format_table
from .genome import Genome, GenomeConfig
from .model import DnaLM, ModelConfig
from .variants import load


@dataclass
class HeadConfig:
    pool_bp: int = 192        # WARNING: NOT Caduceus's 1536: that swallows our context
    hidden: int = 256
    dropout: float = 0.1
    mode: str = "frozen"      # frozen | adapter | full
    lr: float = 1e-3          # head LR; the body gets lr/10 when unfrozen
    epochs: int = 5
    batch_size: int = 32
    window: int = 1024


class VariantClassifier(nn.Module):
    def __init__(self, body: DnaLM, cfg: HeadConfig):
        super().__init__()
        self.body, self.cfg = body, cfg
        h = body.hidden_size
        self.head = nn.Sequential(
            nn.Linear(2 * h, cfg.hidden), nn.GELU(),
            nn.Dropout(cfg.dropout), nn.Linear(cfg.hidden, 1))

        if cfg.mode == "frozen":
            for p in self.body.parameters():
                p.requires_grad = False
        elif cfg.mode == "adapter":
            # Last two blocks + final norm only. The middle ground.
            for p in self.body.parameters():
                p.requires_grad = False
            for blk in self.body.encoder.layers[-2:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.body.norm.parameters():
                p.requires_grad = True

    def _pool(self, tokens: torch.Tensor) -> torch.Tensor:
        """Mean-pool a window CENTRED on the variant. A variant's effect is
        local; pooling the whole sequence dilutes it."""
        h = self.body.embed(tokens)
        L = tokens.shape[1]
        c, half = L // 2, self.cfg.pool_bp // 2
        return h[:, max(0, c - half): min(L, c + half), :].mean(dim=1)

    def forward(self, ref: torch.Tensor, alt: torch.Tensor) -> torch.Tensor:
        v = torch.cat([self._pool(ref), self._pool(alt)], dim=-1)
        return self.head(v).squeeze(-1)          # logits


def make_pairs(genome: Genome, variants: pd.DataFrame, window: int):
    """(ref, alt, y, keep) arrays. Drops reference mismatches.

    keep is a per-input-row bool mask of which variants survived, so callers can
    line scores back up with the right rows. Without it the caller has to guess
    (iloc[:len(scores)]), which silently misassigns labels whenever a dropped
    variant is not at the end of the frame.
    """
    half = window // 2
    refs, alts, ys, keep = [], [], [], []
    for _, v in variants.iterrows():
        t = genome.fetch(v.chrom, int(v.pos) - 1 - half,
                         int(v.pos) - 1 - half + window).copy()
        if t[half] % 6 != BASE_ID.get(v.ref, -1):
            keep.append(False)
            continue
        a = t.copy()
        a[half] = BASE_ID[v.alt]
        refs.append(t)
        alts.append(a)
        ys.append(int(v.label))
        keep.append(True)
    if not refs:
        raise ValueError("no usable variants: check the genome build matches")
    return np.stack(refs), np.stack(alts), np.array(ys, dtype=np.float32), np.array(keep, dtype=bool)


def train_arm(body: DnaLM, cfg: HeadConfig, train_pairs, test_pairs,
              seed: int, device: str) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = VariantClassifier(body, cfg).to(device)

    head_p = list(model.head.parameters())
    body_p = [p for p in model.body.parameters() if p.requires_grad]
    groups = [{"params": head_p, "lr": cfg.lr}]
    if body_p:
        # A tenth of the head LR: the body already knows something and a full
        # LR wipes it out in the first few hundred steps.
        groups.append({"params": body_p, "lr": cfg.lr / 10})
    opt = torch.optim.AdamW(groups, weight_decay=0.01)

    Xr, Xa, y = train_pairs
    # Class imbalance is severe; weight the positive class rather than resample,
    # so every variant is seen every epoch.
    pos_w = torch.tensor([(len(y) - y.sum()) / max(1.0, y.sum())], device=device)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    for ep in range(cfg.epochs):
        model.train()
        perm = np.random.permutation(len(y))
        tot = 0.0
        for i in range(0, len(perm), cfg.batch_size):
            b = perm[i:i + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            out = model(torch.from_numpy(Xr[b]).to(device),
                        torch.from_numpy(Xa[b]).to(device))
            loss = lossf(out, torch.from_numpy(y[b]).to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for g in groups for p in g["params"]], 1.0)
            opt.step()
            tot += loss.item() * len(b)
        print(f"  epoch {ep + 1}/{cfg.epochs} loss {tot / len(perm):.4f}", flush=True)

    model.eval()
    Tr, Ta = test_pairs
    scores = []
    with torch.no_grad():
        for i in range(0, len(Tr), cfg.batch_size):
            scores.append(torch.sigmoid(model(
                torch.from_numpy(Tr[i:i + cfg.batch_size]).to(device),
                torch.from_numpy(Ta[i:i + cfg.batch_size]).to(device)
            )).cpu().numpy())
    return np.concatenate(scores)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["random", "public", "ours"])
    ap.add_argument("--checkpoint", help="required for --arm ours/public")
    ap.add_argument("--mode", default="frozen",
                    choices=["frozen", "adapter", "full"])
    ap.add_argument("--variants", default="data/variants/clinvar.parquet")
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--out", default="results/finetune")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = HeadConfig(mode=args.mode, epochs=args.epochs, window=args.window)

    train_df = load(args.variants, split="train")
    test_df = load(args.variants, split="test")
    print(f"train {len(train_df):,} (pos_rate {train_df.label.mean():.3f})  "
          f"test {len(test_df):,} (pos_rate {test_df.label.mean():.3f})")

    gcfg = GenomeConfig(corpus=args.corpus, window=args.window, split="train")
    genome = Genome(gcfg)

    Xr, Xa, y_tr, _ = make_pairs(genome, train_df, cfg.window)
    Tr, Ta, _, keep_test = make_pairs(genome, test_df, cfg.window)
    # .iloc: keep_test is positional (it tracks make_pairs's row order), and
    # a caller-sliced frame need not have a 0..n-1 index.
    usable_test = test_df.iloc[keep_test].reset_index(drop=True)
    if (~keep_test).any():
        print(f"WARNING: {(~keep_test).sum()}/{len(test_df)} test variants skipped on ref mismatch")

    all_rows, out = [], Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for seed in [int(s) for s in args.seeds.split(",")]:
        print(f"\n-- arm={args.arm} mode={args.mode} seed={seed} --")
        if args.arm == "random":
            torch.manual_seed(seed)              # the floor: no pre-training
            body = DnaLM(ModelConfig(max_len=args.window))
        else:
            if not args.checkpoint:
                raise SystemExit(f"--arm {args.arm} needs --checkpoint")
            body, _ = DnaLM.load(args.checkpoint, strict=False)
            if args.window > body.cfg.max_len:
                raise ValueError(f"--window {args.window} > checkpoint max_len {body.cfg.max_len}")

        scores = train_arm(body, cfg, (Xr, Xa, y_tr), (Tr, Ta), seed, device)
        rows = evaluate(scores, usable_test)
        print(format_table(rows))
        for r in rows:
            all_rows.append({**r, "arm": args.arm, "mode": args.mode, "seed": seed})

    p = out / f"{args.arm}_{args.mode}.json"
    p.write_text(json.dumps(all_rows, indent=2))
    print(f"\nOK: {p}")

    # Mean +/- std over seeds: one row per arm, which is THE TABLE.
    d = pd.DataFrame(all_rows)
    agg = d[d.stratum == "all"].groupby(["arm", "mode"]).agg(
        auroc_mean=("auroc", "mean"), auroc_std=("auroc", "std"),
        auprc_mean=("auprc", "mean"), auprc_std=("auprc", "std"),
        pos_rate=("pos_rate", "first"), n_seeds=("seed", "nunique"))
    print("\n" + agg.to_string())


if __name__ == "__main__":
    main()
