#!/usr/bin/env python3
"""Stage 2: the diagnosis head, and THE TABLE.

Architecture:

   ref seq -> body -> mean-pool 128-256 bp CENTRED on the variant -> vec_ref
   alt seq -> body -> (same weights, same pooling)                -> vec_alt
                      concat [vec_ref ; vec_alt]  ->  MLP  ->  P(pathogenic)

Concatenate, don't subtract: Caduceus found it better to hand the head both
vectors and let it learn which comparison matters.

Three arms, differing ONLY in where the body's weights came from:
   A) random             random init, the floor
   B) caduceus / ntv2    public checkpoints: what a real pre-training budget buys
   C) dnalm              our own pre-trained checkpoint
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from queue import Full, Queue

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from tqdm import tqdm

from .encoders import ENCODERS, canonical, load_encoder, set_trainable
from .evaluate import BASE_ID, evaluate, format_table
from .files import sha256
from .genome import Genome, GenomeConfig, reverse_complement
from .model import DnaLM, ModelConfig
from .variants import gene_disjoint_split, load


@dataclass
class HeadConfig:
    pool_bp: int = 192        # WARNING: NOT Caduceus's 1536: that swallows our context
    hidden: int = 256
    dropout: float = 0.1
    mode: str = "frozen"      # frozen | adapter | full
    lr: float = 1e-3          # head LR; the body gets lr/10 when unfrozen
    weight_decay: float = 0.01
    warmup_frac: float = 0.1
    epochs: int = 5
    batch_size: int = 32
    window: int = 1024
    bf16: bool = True
    rc_augment: bool = True
    average_rc: bool = True


def _recommended_extract_batch_size(device: str, fallback: int) -> int:
    """Scale read-only embedding extraction batch size to available GPU VRAM."""
    if device != "cuda" or not torch.cuda.is_available():
        return fallback
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if vram_gb >= 32.0:       # A100 40GB / 80GB
        return max(fallback, 512)
    if vram_gb >= 14.0:       # 16GB–24GB GPUs
        return max(fallback, 384)
    return max(fallback, 256) # 8GB GPUs (e.g., RTX 4060 Laptop)


def _prefetch_batches(batches, device: str, queue_size: int = 4):
    """Overlap CPU slice/RC prep + pinned host transfer with GPU forward passes."""
    q: Queue = Queue(maxsize=queue_size)
    sentinel = object()
    stop = threading.Event()
    use_cuda = device == "cuda"

    def _put(item) -> bool:
        # A blocking put deadlocks once the consumer is gone: job 327550 hit a
        # CUDA OOM, the producer sat on a full queue, and interpreter exit
        # waited on that thread, holding the GPU for hours. Give up on stop.
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except Full:
                continue
        return False

    def _producer() -> None:
        try:
            for item in batches:
                if use_cuda:
                    item = tuple(
                        t.pin_memory() if isinstance(t, torch.Tensor) else t
                        for t in item
                    )
                if not _put(item):
                    return
        except BaseException as exc:
            _put(exc)
        finally:
            _put(sentinel)

    worker = threading.Thread(target=_producer, name="prefetch", daemon=True)
    worker.start()
    try:
        while True:
            item = q.get()
            if item is sentinel:
                break
            if isinstance(item, BaseException):
                raise item
            yield tuple(
                t.to(device, non_blocking=use_cuda) if isinstance(t, torch.Tensor) else t
                for t in item
            )
    finally:
        stop.set()
        worker.join()


class VariantClassifier(nn.Module):
    def __init__(self, body: DnaLM, cfg: HeadConfig):
        super().__init__()
        self.body, self.cfg = body, cfg
        h = body.hidden_size
        self.head = nn.Sequential(
            nn.Linear(2 * h, cfg.hidden), nn.GELU(),
            nn.Dropout(cfg.dropout), nn.Linear(cfg.hidden, 1))
        set_trainable(self.body, cfg.mode)

    def pool_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Mean-pool a window CENTRED on the variant. A variant's effect is
        local; pooling the whole sequence dilutes it."""
        if hasattr(self.body, "embed_pool_center"):
            return self.body.embed_pool_center(tokens, self.cfg.pool_bp)
        h = self.body.embed(tokens)
        L = tokens.shape[1]
        c, half = L // 2, self.cfg.pool_bp // 2
        return h[:, max(0, c - half): min(L, c + half), :].mean(dim=1)

    def forward_pooled(self, vec_ref: torch.Tensor, vec_alt: torch.Tensor) -> torch.Tensor:
        v = torch.cat([vec_ref, vec_alt], dim=-1)
        return self.head(v).squeeze(-1)

    def forward(self, ref: torch.Tensor, alt: torch.Tensor) -> torch.Tensor:
        return self.forward_pooled(self.pool_tokens(ref), self.pool_tokens(alt))


def make_pairs(genome: Genome, variants: pd.DataFrame, window: int):
    """Return (ref, alt, y, keep_mask) stored compactly as uint8 tokens (0..10).

    Drops reference mismatches and returns `keep_mask` so downstream DataFrames
    stay 1:1 aligned with predictions.
    """
    half = window // 2
    n_total = len(variants)
    refs = np.empty((n_total, window), dtype=np.uint8)
    alts = np.empty((n_total, window), dtype=np.uint8)
    ys = np.empty(n_total, dtype=np.float32)
    keep = np.zeros(n_total, dtype=bool)

    chroms = variants["chrom"].tolist()
    poss = variants["pos"].to_numpy(dtype=np.int64)
    ref_bases = variants["ref"].tolist()
    alt_bases = variants["alt"].tolist()
    labels = variants["label"].to_numpy(dtype=np.float32)

    j = 0
    for i in range(n_total):
        start = int(poss[i]) - 1 - half
        t = genome.fetch(chroms[i], start, start + window)
        if int(t[half]) % 6 != BASE_ID.get(ref_bases[i], -1):
            continue
        t_u8 = np.asarray(t, dtype=np.uint8)
        refs[j] = t_u8
        alts[j] = t_u8
        alts[j, half] = BASE_ID[alt_bases[i]]
        ys[j] = labels[i]
        keep[i] = True
        j += 1

    if j == 0:
        raise ValueError("no usable variants: check the genome build matches")
    return refs[:j], alts[:j], ys[:j], keep


def subsample_stratified(df: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    """Deterministic stratified subsample by (label, consequence) for label-fraction ablations."""
    if frac >= 1.0:
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    parts = []
    group_cols = ["label", "consequence"] if "consequence" in df.columns else ["label"]
    for _, grp in df.groupby(group_cols, sort=True):
        k = max(1, int(round(len(grp) * frac)))
        idx = rng.choice(len(grp), size=min(k, len(grp)), replace=False)
        parts.append(grp.iloc[idx])
    return pd.concat(parts, ignore_index=True)


@torch.inference_mode()
def _extract_pooled_cache(
    classifier: VariantClassifier,
    refs: np.ndarray,
    alts: np.ndarray,
    batch_size: int,
    device: str,
    amp: bool,
    split_name: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute pooled [ref, alt] embeddings once when backbone is frozen.

    Packs [ref, alt, ref_rc, alt_rc] into a single stacked batch per step so
    tokenization and GPU forward passes execute once instead of 4 times.
    """
    classifier.eval()
    n = len(refs)
    d = classifier.body.hidden_size
    v_refs = torch.empty((n, d), dtype=torch.float16)
    v_alts = torch.empty((n, d), dtype=torch.float16)
    avg_rc = classifier.cfg.average_rc

    def _batch_iter():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            rb_np = refs[start:end]
            ab_np = alts[start:end]
            if avg_rc:
                stacked_np = np.concatenate(
                    [rb_np, ab_np, reverse_complement(rb_np), reverse_complement(ab_np)],
                    axis=0,
                )
            else:
                stacked_np = np.concatenate([rb_np, ab_np], axis=0)
            yield start, end, torch.from_numpy(stacked_np).long()

    pbar = tqdm(
        total=n,
        desc=f"extract[{split_name or 'split'}]",
        unit="var",
        dynamic_ncols=True,
    )
    for start, end, stacked in _prefetch_batches(_batch_iter(), device=device, queue_size=4):
        b = end - start
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            pooled = classifier.pool_tokens(stacked)
            if avg_rc:
                vr = 0.5 * (pooled[:b] + pooled[2 * b : 3 * b])
                va = 0.5 * (pooled[b : 2 * b] + pooled[3 * b : 4 * b])
            else:
                vr = pooled[:b]
                va = pooled[b : 2 * b]

        v_refs[start:end] = vr.to(dtype=torch.float16, device="cpu")
        v_alts[start:end] = va.to(dtype=torch.float16, device="cpu")
        pbar.update(b)
    pbar.close()

    return v_refs, v_alts


@torch.inference_mode()
def predict_pairs(
    model: VariantClassifier,
    pairs: tuple[np.ndarray, np.ndarray],
    batch_size: int,
    device: str,
    amp: bool,
    cached_vecs: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> np.ndarray:
    model.eval()
    scores = []
    if cached_vecs is not None:
        Vr, Va = cached_vecs
        for i in range(0, len(Vr), batch_size):
            logits = model.forward_pooled(
                Vr[i:i + batch_size].to(device=device, dtype=torch.float32),
                Va[i:i + batch_size].to(device=device, dtype=torch.float32),
            )
            scores.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(scores)

    Tr, Ta = pairs
    for i in range(0, len(Tr), batch_size):
        rb_np = Tr[i:i + batch_size]
        ab_np = Ta[i:i + batch_size]
        rb = torch.from_numpy(rb_np).to(device=device, dtype=torch.long, non_blocking=True)
        ab = torch.from_numpy(ab_np).to(device=device, dtype=torch.long, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(rb, ab).float()
            if model.cfg.average_rc:
                rb_rc = torch.from_numpy(reverse_complement(rb_np)).to(device=device, dtype=torch.long, non_blocking=True)
                ab_rc = torch.from_numpy(reverse_complement(ab_np)).to(device=device, dtype=torch.long, non_blocking=True)
                logits_rc = model(rb_rc, ab_rc).float()
                logits = 0.5 * (logits + logits_rc)
        scores.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(scores)


def train_arm(
    body: DnaLM,
    cfg: HeadConfig,
    train_pairs: tuple[np.ndarray, np.ndarray, np.ndarray],
    val_pairs: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    seed: int,
    device: str,
    frozen_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> VariantClassifier:
    torch.manual_seed(seed)
    np.random.seed(seed)
    amp = cfg.bf16 and device == "cuda"
    model = VariantClassifier(body, cfg).to(device)

    head_p = list(model.head.parameters())
    body_p = [p for p in model.body.parameters() if p.requires_grad]
    groups = [{"params": head_p, "lr": cfg.lr}]
    if body_p:
        # A tenth of the head LR: the body already knows something and a full
        # LR wipes it out in the first few hundred steps.
        groups.append({"params": body_p, "lr": cfg.lr / 10})
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)

    Xr, Xa, y = train_pairs
    steps_per_epoch = math.ceil(len(y) / cfg.batch_size)
    total_steps = max(1, cfg.epochs * steps_per_epoch)
    warmup_steps = int(cfg.warmup_frac * total_steps)

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    pos_w = torch.tensor([(len(y) - y.sum()) / max(1.0, y.sum())], device=device)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    best_auprc = -1.0
    best_state = None
    use_cache = cfg.mode == "frozen" and frozen_cache is not None

    for ep in range(cfg.epochs):
        model.train()
        perm = np.random.permutation(len(y))
        tot = 0.0
        for i in range(0, len(perm), cfg.batch_size):
            b = perm[i:i + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            if use_cache:
                Vr, Va = frozen_cache["train"]
                out = model.forward_pooled(
                    Vr[b].to(device=device, dtype=torch.float32),
                    Va[b].to(device=device, dtype=torch.float32),
                )
            else:
                rb_np, ab_np = Xr[b], Xa[b]
                if cfg.rc_augment:
                    flip = np.random.random(len(b)) < 0.5
                    if flip.any():
                        rb_np = rb_np.copy()
                        ab_np = ab_np.copy()
                        rb_np[flip] = reverse_complement(rb_np[flip])
                        ab_np[flip] = reverse_complement(ab_np[flip])
                rb = torch.from_numpy(rb_np).to(device=device, dtype=torch.long, non_blocking=True)
                ab = torch.from_numpy(ab_np).to(device=device, dtype=torch.long, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    out = model(rb, ab).float()

            loss = lossf(out, torch.from_numpy(y[b]).to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for g in groups for p in g["params"]], 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)

        msg = f"  epoch {ep + 1}/{cfg.epochs} train_loss {tot / len(perm):.4f}"
        if val_pairs is not None:
            Vr_val, Va_val, y_val = val_pairs
            val_scores = predict_pairs(
                model,
                (Vr_val, Va_val),
                cfg.batch_size,
                device,
                amp,
                cached_vecs=frozen_cache.get("val") if use_cache else None,
            )
            val_auprc = float(average_precision_score(y_val, val_scores))
            msg += f"  val_auprc {val_auprc:.4f}"
            if val_auprc > best_auprc:
                best_auprc = val_auprc
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                    if any(k.startswith(n) for n, p in model.named_parameters() if p.requires_grad)
                }
        print(msg, flush=True)

    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    return model


def _sha256(path: str | Path) -> str:
    """Short content hash of a file or directory, for run identities."""
    return sha256(path)[:16]


def encoder_fingerprint(arm: str, checkpoint: str | None) -> str:
    """What the encoder's weights are, not where they live.

    Resumed pretraining overwrites ckpt_last.pt in place, so a path would let a
    retry pair a seed trained on the old weights with seeds trained on the new.
    """
    if canonical(arm) == "random":
        return "random-init"          # weights come from the per-seed RNG
    if checkpoint and Path(checkpoint).exists():
        return f"sha256:{_sha256(checkpoint)}"
    return f"id:{checkpoint or 'default'}"   # Hugging Face hub id


def run_identity(args: argparse.Namespace, cfg: HeadConfig) -> dict:
    """Everything that shapes a seed's head and metrics. A completed seed is
    reused only by a run with the same identity (ADR 0001)."""
    return {
        "arm": canonical(args.arm),
        "checkpoint": args.checkpoint,
        "encoder": encoder_fingerprint(args.arm, args.checkpoint),
        "data_version": _sha256(args.variants),
        "corpus": _sha256(Path(args.corpus, "index.json")),
        "eval_extra": {Path(e).stem: _sha256(e) for e in args.eval_extra},
        "split_col": args.split_col,
        "label_frac": args.label_frac,
        "train_settings": asdict(cfg),
    }


class SeedStore:
    """Completed fine-tuning seeds of one run identity, one directory each.

    A seed directory holds head.pt and rows.json and is published with one
    rename, so an interrupted seed leaves no directory and is simply rerun.
    """

    def __init__(self, root: str | Path, tag: str, identity: dict):
        blob = json.dumps(identity, sort_keys=True).encode()
        self.key = hashlib.sha256(blob).hexdigest()[:12]
        self.dir = Path(root) / f"{tag}_{self.key}"
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "identity.json").write_text(json.dumps(identity, indent=2))

    def _seed_dir(self, seed: int) -> Path:
        return self.dir / f"seed{seed}"

    def rows(self, seed: int) -> list[dict] | None:
        d = self._seed_dir(seed)
        if (d / "head.pt").exists() and (d / "rows.json").exists():
            return json.loads((d / "rows.json").read_text())
        return None

    def publish(self, seed: int, head: dict[str, torch.Tensor], rows: list[dict]) -> None:
        final = self._seed_dir(seed)
        tmp = self.dir / f".seed{seed}.partial"
        shutil.rmtree(tmp, ignore_errors=True)   # left by an interrupted publish
        tmp.mkdir()
        torch.save(head, tmp / "head.pt")
        (tmp / "rows.json").write_text(json.dumps(rows, indent=2))
        shutil.rmtree(final, ignore_errors=True)  # an incomplete earlier attempt
        os.replace(tmp, final)


def trained_state(model: VariantClassifier) -> dict[str, torch.Tensor]:
    """The trained part of the classifier: the head, plus the body parameters
    that adapter or full mode unfroze."""
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in names}


def _cache_file_path(
    cache_dir: str | None,
    arm: str,
    encoder: str,
    data_version: str,
    split_col: str,
    window: int,
    pool_bp: int,
    average_rc: bool,
) -> Path | None:
    if not cache_dir:
        return None
    # The encoder fingerprint and data version, not the checkpoint path: an
    # overwritten checkpoint or rebuilt variant table must not reuse stale
    # embeddings.
    key = (f"{arm}|{encoder}|{data_version}|{split_col}|w{window}|p{pool_bp}"
           f"|rc{int(average_rc)}")
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    p = Path(cache_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{arm}_{split_col}_{digest}.pt"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ENCODERS,
                    help="encoder to fine-tune")
    ap.add_argument("--checkpoint",
                    help=".pt file for dnalm (required); HF id or local dir for "
                         "caduceus/ntv2 (optional, wrapper default otherwise)")
    ap.add_argument("--mode", default="frozen",
                    choices=["frozen", "adapter", "full"])
    ap.add_argument("--variants", default="data/variants/clinvar.parquet")
    ap.add_argument("--split-col", default="split",
                    choices=["split", "gene_split"],
                    help="chromosome split ('split') or gene-disjoint ('gene_split')")
    ap.add_argument("--label-frac", type=float, default=1.0,
                    help="fraction of training variants to keep (e.g. 0.1, 0.3, 1.0)")
    ap.add_argument("--eval-extra", nargs="*", default=[],
                    help="optional extra parquet files to score (e.g. traitgym.parquet)")
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--cache-batch-size", type=int, default=0,
                    help="batch size for frozen embedding extraction (0 = auto-scale by GPU VRAM)")
    ap.add_argument("--cache-dir", default="data/cache/finetune",
                    help="directory to persist frozen pooled embeddings (empty string to disable)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--no-rc-augment", action="store_true")
    ap.add_argument("--out", default="results/finetune")
    ap.add_argument("--seed-store", default="runs/finetune",
                    help="where each completed seed's head and metric rows are "
                         "kept, so a retry skips finished seeds")
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = HeadConfig(
        mode=args.mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        window=args.window,
        bf16=not args.no_bf16,
        rc_augment=not args.no_rc_augment,
    )
    amp = cfg.bf16 and device == "cuda"

    # Completed seeds survive an interruption (walltime, node loss) and are
    # reused by a retry with the same identity; only the rest are trained.
    tag = f"{args.arm}_{args.mode}_frac{int(round(args.label_frac * 100))}_{args.split_col}"
    identity = run_identity(args, cfg)
    store = SeedStore(args.seed_store, tag, identity)
    seeds = [int(s) for s in args.seeds.split(",")]
    pending = [s for s in seeds if store.rows(s) is None]
    done = [s for s in seeds if s not in pending]
    print(f"seed store {store.dir}: reusing seeds {done or 'none'}, "
          f"training {pending or 'none'}")
    if not pending:
        _write_results(Path(args.out), tag, [r for s in seeds for r in store.rows(s)])
        return

    extract_bs = (
        args.cache_batch_size
        if args.cache_batch_size > 0
        else _recommended_extract_batch_size(device, cfg.batch_size)
    )

    full_df = load(args.variants)
    if args.split_col == "gene_split":
        if "gene_split" not in full_df.columns:
            full_df = gene_disjoint_split(full_df)
        train_df = full_df[full_df.gene_split == "train"].reset_index(drop=True)
        val_df = full_df[(full_df.gene_split == "train") & (full_df.split == "val")].reset_index(drop=True)
        if len(val_df):
            train_df = train_df[train_df.split != "val"].reset_index(drop=True)
        test_df = full_df[full_df.gene_split == "test"].reset_index(drop=True)
    else:
        train_df = full_df[full_df.split == "train"].reset_index(drop=True)
        val_df = full_df[full_df.split == "val"].reset_index(drop=True)
        test_df = full_df[full_df.split == "test"].reset_index(drop=True)

    print(f"split={args.split_col}  train={len(train_df):,} (pos={train_df.label.mean():.3f})  "
          f"val={len(val_df):,}  test={len(test_df):,} (pos={test_df.label.mean():.3f})")

    gcfg = GenomeConfig(corpus=args.corpus, window=args.window, split="train")
    genome = Genome(gcfg)

    val_pairs = None
    if len(val_df):
        Vr, Va, y_val, keep_val = make_pairs(genome, val_df, cfg.window)
        if (~keep_val).any():
            print(f"WARNING: {(~keep_val).sum()}/{len(val_df)} val variants skipped on ref mismatch")
        if len(np.unique(y_val)) == 2:
            val_pairs = (Vr, Va, y_val)

    Tr, Ta, _, keep_test = make_pairs(genome, test_df, cfg.window)
    usable_test = test_df[keep_test].reset_index(drop=True)
    if (~keep_test).any():
        print(f"WARNING: {(~keep_test).sum()}/{len(test_df)} test variants skipped on ref mismatch")

    extra_sets = []
    for ep in args.eval_extra:
        edf = load(ep)
        Er, Ea, _, keep_e = make_pairs(genome, edf, cfg.window)
        extra_sets.append((Path(ep).stem, edf[keep_e].reset_index(drop=True), (Er, Ea)))

    full_train_pairs = (
        make_pairs(genome, train_df, cfg.window)[:3]
        if args.label_frac >= 1.0
        else None
    )

    def pool_frozen(body_seed: int) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Pooled [ref, alt] embeddings of every split from one frozen body."""
        body = load_encoder(args.arm, args.checkpoint, window=args.window, seed=body_seed)
        clf = VariantClassifier(body, cfg).to(device)
        cache = {
            "train": _extract_pooled_cache(
                clf, full_train_pairs[0], full_train_pairs[1],
                extract_bs, device, amp, split_name="train",
            ),
            "test": _extract_pooled_cache(
                clf, Tr, Ta, extract_bs, device, amp, split_name="test",
            ),
        }
        if val_pairs is not None:
            cache["val"] = _extract_pooled_cache(
                clf, val_pairs[0], val_pairs[1],
                extract_bs, device, amp, split_name="val",
            )
        for name, _, (Er, Ea) in extra_sets:
            cache[f"extra:{name}"] = _extract_pooled_cache(
                clf, Er, Ea, extract_bs, device, amp, split_name=name,
            )
        del clf, body
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        return cache

    # A frozen body is a fixed feature extractor, so every frozen arm trains
    # its head on pooled embeddings taken once in eval mode. The random body
    # is a different extractor per seed: it is pooled per seed, not skipped.
    # Before ticket 04 it bypassed this path and trained through a body left
    # in train mode (dropout on, single-strand augmentation), so the random
    # control differed from Caduceus in more than its weights.
    use_frozen_cache = cfg.mode == "frozen" and args.label_frac >= 1.0
    per_seed_body = use_frozen_cache and canonical(args.arm) == "random"
    frozen_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
    if use_frozen_cache and not per_seed_body:
        cache_path = _cache_file_path(
            args.cache_dir, args.arm, identity["encoder"], identity["data_version"],
            args.split_col,
            cfg.window, cfg.pool_bp, cfg.average_rc,
        )
        if cache_path is not None and cache_path.exists():
            print(f"loading cached frozen embeddings from {cache_path}...", flush=True)
            frozen_cache = torch.load(cache_path, map_location="cpu", weights_only=True)
        else:
            print(
                f"caching frozen backbone embeddings once across seeds "
                f"(extract_batch_size={extract_bs})...",
                flush=True,
            )
            frozen_cache = pool_frozen(body_seed=0)
            if cache_path is not None:
                torch.save(frozen_cache, cache_path)
                print(f"saved frozen embedding cache to {cache_path}", flush=True)

        if full_train_pairs is not None:
            full_train_pairs = (np.empty((0, 0), dtype=np.uint8), np.empty((0, 0), dtype=np.uint8), full_train_pairs[2])
        if val_pairs is not None:
            val_pairs = (np.empty((0, 0), dtype=np.uint8), np.empty((0, 0), dtype=np.uint8), val_pairs[2])
        Tr = np.empty((0, 0), dtype=np.uint8)
        Ta = np.empty((0, 0), dtype=np.uint8)
        gc.collect()

    # Every result row names its run: the identity fields a reader groups by,
    # with the arm as typed (not canonical) and the seed store key.
    run_fields = {
        "arm": args.arm, "mode": args.mode, "run_key": store.key,
        **{k: identity[k] for k in ("label_frac", "split_col", "checkpoint",
                                    "encoder", "data_version", "train_settings")},
    }

    for seed in pending:
        print(f"\n-- arm={args.arm} mode={args.mode} frac={args.label_frac} seed={seed} --")
        if full_train_pairs is not None:
            train_pairs = full_train_pairs
        else:
            sub_df = subsample_stratified(train_df, args.label_frac, seed)
            train_pairs = make_pairs(genome, sub_df, cfg.window)[:3]

        if per_seed_body:
            # Not written to the disk cache: the seed store keeps the result,
            # and three 32.5M-body caches would cost ~9 GB of home quota.
            print(f"pooling frozen random body for seed {seed} "
                  f"(extract_batch_size={extract_bs})...", flush=True)
            frozen_cache = pool_frozen(body_seed=seed)
        if frozen_cache is not None:
            hidden_dim = int(frozen_cache["train"][0].shape[-1])
            body = DnaLM(ModelConfig(hidden=hidden_dim, layers=1, heads=1, ffn=4, max_len=16))
        else:
            body = load_encoder(args.arm, args.checkpoint, window=args.window, seed=seed)

        model = train_arm(body, cfg, train_pairs, val_pairs, seed, device, frozen_cache=frozen_cache)

        scores = predict_pairs(
            model, (Tr, Ta), cfg.batch_size, device, amp,
            cached_vecs=frozen_cache["test"] if frozen_cache is not None else None,
        )
        rows = evaluate(scores, usable_test)
        print(format_table(rows))
        seed_rows = [{**r, "benchmark": "clinvar_test", **run_fields, "seed": seed}
                     for r in rows]

        for name, edf, epairs in extra_sets:
            escores = predict_pairs(
                model, epairs, cfg.batch_size, device, amp,
                cached_vecs=frozen_cache[f"extra:{name}"] if frozen_cache is not None else None,
            )
            erows = evaluate(escores, edf)
            print(f"\n[extra: {name}]")
            print(format_table(erows))
            seed_rows += [{**r, "benchmark": name, **run_fields, "seed": seed}
                          for r in erows]

        store.publish(seed, trained_state(model), seed_rows)
        print(f"seed {seed} saved to {store.dir}", flush=True)

    _write_results(Path(args.out), tag, [r for s in seeds for r in store.rows(s)])


def _write_results(out: Path, tag: str, all_rows: list[dict]) -> None:
    """One row per seed, benchmark and stratum, from the completed seeds."""
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{tag}.json"
    p.write_text(json.dumps(all_rows, indent=2))
    print(f"\nOK: {p}")

    d = pd.DataFrame(all_rows)
    agg = d[d.stratum == "all"].groupby(["benchmark", "arm", "mode", "label_frac"]).agg(
        auroc_mean=("auroc", "mean"), auroc_std=("auroc", "std"),
        auprc_mean=("auprc", "mean"), auprc_std=("auprc", "std"),
        pos_rate=("pos_rate", "first"), n_seeds=("seed", "nunique"))
    print("\n" + agg.to_string())


if __name__ == "__main__":
    main()