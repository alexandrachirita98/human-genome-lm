#!/usr/bin/env python3
"""Where does a training step's time go? Run on the GPU you will train on.

    python scripts/profile_step.py                     # the main-run config
    python scripts/profile_step.py --layers 6 --hidden 384 --batch-size 64

Prints three things:

  1. Each phase timed alone, with a GPU sync around it: sample (CPU),
     host->device copy, masking, forward, backward, optimiser.
  2. Pipelined steps/s: plain train_step() calls with no sync in between, the
     way pretrain.py runs. If this is close to 1 / (GPU phases), CPU sampling
     is hidden behind GPU work. If it is close to 1 / (all phases), something
     still syncs every step.
  3. Achieved TFLOP/s against the A100's bf16 peak, and the top CUDA kernels,
     so the next optimisation is picked from data.

It also runs a few steps under torch.cuda.set_sync_debug_mode("warn"), which
prints a warning for every host sync left in the step.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dnalm.model import mask_tokens, weighted_mlm_loss          # noqa: E402
from dnalm.pretrain import Trainer, TrainConfig                 # noqa: E402

A100_BF16_PEAK = 312e12


def step_flops(cfg: TrainConfig) -> float:
    """Forward + backward FLOPs of one step: 6 * params * tokens for the
    matmuls, plus 12 * B * L * W^2 * d for attention scores and values."""
    m, B, W = cfg.model, cfg.batch_size, cfg.genome.window
    per_layer = 4 * m.hidden ** 2 + 2 * m.hidden * m.ffn
    return (6 * m.layers * per_layer * B * W
            + 12 * m.layers * B * W * W * m.hidden)


def timed(fn, sync):
    sync()
    t = time.perf_counter()
    out = fn()
    sync()
    return out, time.perf_counter() - t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--layers", type=int, default=10)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--no-conservation", action="store_true")
    ap.add_argument("--steps", type=int, default=50, help="per measurement")
    ap.add_argument("--smoke", action="store_true",
                    help="chr21/22-only corpus: train on chr21, validate on chr22")
    args = ap.parse_args()

    cfg = TrainConfig(batch_size=args.batch_size, warmup=10, steps=10**6)
    cfg.model.layers, cfg.model.hidden = args.layers, args.hidden
    cfg.model.ffn = 4 * args.hidden
    cfg.model.max_len = max(cfg.model.max_len, args.window)
    cfg.genome.window, cfg.genome.corpus = args.window, args.corpus
    cfg.use_conservation = not args.no_conservation
    if args.smoke:
        cfg.genome.split, cfg.val_split = "val", "test"

    t = Trainer(cfg, Path(tempfile.mkdtemp(prefix="profile-")))
    cuda = t.dev == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)

    for _ in range(10):                     # warm-up: allocator, autotune, bigWig cache
        t.train_step()
    sync()

    # 1. phases, each alone
    phases = {k: 0.0 for k in ("sample", "h2d", "mask", "forward", "backward", "optimiser")}
    for _ in range(args.steps):
        (tok, wt), dt = timed(lambda: t.train_genome.sample(cfg.batch_size, t.rng), sync)
        phases["sample"] += dt

        def h2d():
            a, b = torch.from_numpy(tok), torch.from_numpy(wt)
            if cuda:
                a, b = a.pin_memory(), b.pin_memory()
            return a.to(t.dev, non_blocking=True), b.to(t.dev, non_blocking=True)
        (tok_d, wt_d), dt = timed(h2d, sync); phases["h2d"] += dt
        (inp, tgt), dt = timed(lambda: mask_tokens(tok_d, t.trng, cfg.mask_prob), sync)
        phases["mask"] += dt

        t.model.train(); t.opt.zero_grad(set_to_none=True)

        def fwd():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=t.amp):
                padded = bool((tok == 10).any())       # PAD; as Trainer._batch
                try:
                    lg = t.model.logits(inp, padded)
                except TypeError:                         # older model.py
                    lg = t.model.logits(inp)
                return weighted_mlm_loss(lg, tgt,
                                         wt_d if cfg.use_conservation else None)
        loss, dt = timed(fwd, sync); phases["forward"] += dt
        _, dt = timed(loss.backward, sync); phases["backward"] += dt

        def opt():
            torch.nn.utils.clip_grad_norm_(t.model.parameters(), cfg.grad_clip)
            t.opt.step(); t.sched.step()
        _, dt = timed(opt, sync); phases["optimiser"] += dt

    ms = {k: 1000 * v / args.steps for k, v in phases.items()}
    total = sum(ms.values())
    gpu = total - ms["sample"]
    print(f"\n{t.model.cfg.layers} layers, hidden {t.model.cfg.hidden}, "
          f"window {cfg.genome.window}, batch {cfg.batch_size}, "
          f"conservation {'on' if cfg.use_conservation else 'off'}")
    print("\nphase        ms/step   share")
    for k, v in ms.items():
        print(f"  {k:<10} {v:8.1f}  {100 * v / total:5.1f}%")
    print(f"  {'sum':<10} {total:8.1f}")

    # 2. pipelined, exactly as pretrain.py runs it
    sync(); t0 = time.perf_counter()
    for _ in range(args.steps):
        last = t.train_step()
    if torch.is_tensor(last):           # older train_step returned a float
        last.item()
    sync()
    piped = 1000 * (time.perf_counter() - t0) / args.steps
    print(f"\npipelined    {piped:8.1f} ms/step   {1000 / piped:.2f} steps/s")
    print(f"  floor if sampling fully hidden: {gpu:.1f} ms;  "
          f"if nothing overlaps: {total:.1f} ms")

    # 3. efficiency and the kernels that cost the most
    fl = step_flops(cfg)
    print(f"\n{fl / 1e12:.2f} TFLOP/step  ->  {fl / (piped / 1000) / 1e12:.1f} TFLOP/s"
          + (f"  ({100 * fl / (piped / 1000) / A100_BF16_PEAK:.0f}% of A100 bf16 peak)"
             if cuda else ""))

    if cuda:
        print("\nsync check (one warning per host sync left in a step):", flush=True)
        torch.cuda.set_sync_debug_mode("warn")
        for _ in range(3):
            t.train_step()
        torch.cuda.set_sync_debug_mode(0)
        sync()

        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                t.train_step()
            sync()
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))


if __name__ == "__main__":
    main()
