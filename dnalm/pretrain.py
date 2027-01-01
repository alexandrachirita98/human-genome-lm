#!/usr/bin/env python3
"""Stage 1: masked-language-model pre-training. Checkpoints every 30 min, resumes.

Run:
  python -m dnalm.pretrain --steps 200 --smoke
  python -m dnalm.pretrain --config configs/main.json --out runs/main
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import time
import uuid
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import torch

from .conserve import ConservationConfig
from .files import sha256, write_atomic
from .genome import PAD_TOKEN, Genome, GenomeConfig
from .model import DnaLM, ModelConfig, mask_tokens, weighted_mlm_loss
from .msa import blind_masked_columns

LN4 = math.log(4)     # 1.386, the "random guessing" line.

# Where a run stands, in run.json and in every checkpoint. Paused and complete
# are both clean stops; only complete ends the run.
RUNNING, PAUSED, COMPLETE = "running", "paused", "complete"


@dataclass
class TrainConfig:
    steps: int = 200_000
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 0.01
    warmup: int = 2_000
    grad_clip: float = 1.0
    mask_prob: float = 0.15
    accum: int = 1
    bf16: bool = True
    seed: int = 1
    log_every: int = 50
    val_every: int = 2_000
    val_batches: int = 20
    # Wall-clock, so it survives any step rate. 30 min bounds what a sudden
    # node loss costs a run spread over several allocations.
    ckpt_every_min: float = 30.0
    # Zero keeps the short runs' per-checkpoint series. Long runs retain
    # intermediate snapshots only at fixed multiples, regardless of pauses.
    snapshot_every_steps: int = 0
    max_hours: float = 0.0            # >0: stop cleanly before this job's walltime
    stop_at: int = 0                  # >0: stop cleanly at this step (resume test)
    use_conservation: bool = True     # the headline A/B
    # Which split validate() measures. "val" (chr21) for every real run; the
    # smoke run moves it to "test" (chr22) because the mini corpus holds only
    # chr21 and chr22, so chr21 is already the smoke run's train split.
    val_split: str = "val"
    model: ModelConfig = field(default_factory=ModelConfig)
    genome: GenomeConfig = field(default_factory=GenomeConfig)


# What a checkpoint must hold to continue training, not merely to be scored.
_CKPT_KEYS = {"state", "opt", "sched", "step", "np_rng", "torch_rng",
              "train_cfg"}


class ResumeError(RuntimeError):
    """A requested resume cannot continue the run it was pointed at."""


# Settings that belong to one allocation rather than to the run: each Slurm job
# gets its own walltime safety net, the resume gate interrupts with --stop-at,
# and the checkpoint cadence never touches the trajectory. Every other field
# (steps, lr, warmup, model, data) defines the run itself, and changing one
# would continue a different experiment, or a different LR schedule, from the
# saved weights.
ALLOCATION_FIELDS = {"max_hours", "stop_at", "ckpt_every_min"}
# The corpus path may move (a restore reads the same data from another
# directory); the corpus itself may not. Resume compares the index.json hash
# saved in every checkpoint rather than the path.
RELOCATABLE_FIELDS = {"genome.corpus"}


def corpus_fingerprint(corpus: str | Path) -> str | None:
    p = Path(corpus) / "index.json"
    return sha256(p) if p.exists() else None


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out |= _flatten(v, f"{prefix}{k}.")
        else:
            out[f"{prefix}{k}"] = str(v)     # Path and str compare equal
    return out


def config_differences(saved: dict, current: dict) -> list[str]:
    """`field: saved -> current` for every run-defining field that differs."""
    a, b = _flatten(saved), _flatten(current)
    # Older checkpoints saved every periodic checkpoint as a snapshot.
    a.setdefault("snapshot_every_steps", "0")
    return [f"{k}: {a.get(k, '<absent>')} -> {b.get(k, '<absent>')}"
            for k in sorted(a.keys() | b.keys())
            if k not in ALLOCATION_FIELDS | RELOCATABLE_FIELDS
            and a.get(k) != b.get(k)]


class Trainer:
    def __init__(self, cfg: TrainConfig, out: Path):
        self.cfg, self.out = cfg, Path(out)
        # Nothing is written into `out` until run(): a requested resume that
        # fails must leave the previous allocation's run metadata untouched.

        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"device {self.dev}", flush=True)
        if self.dev == "cuda":
            print(f"  {torch.cuda.get_device_name(0)}", flush=True)

        # Seed the global torch RNG before the model exists. Weight init
        # (`self.apply(self._init)`) and dropout both draw from the global
        # stream rather than from self.trng, so without this two runs with the
        # same --seed produce different models and no resume is bit-exact.
        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)

        self.model = DnaLM(cfg.model).to(self.dev)
        print(f"params {cfg.model.params_millions():.1f}M", flush=True)

        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr,
                                     weight_decay=cfg.weight_decay,
                                     betas=(0.9, 0.98))
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, self._lr_lambda)
        self.amp = cfg.bf16 and self.dev == "cuda"

        gcfg = cfg.genome
        gcfg.conservation = ConservationConfig(
            **{**asdict(gcfg.conservation), "enabled": cfg.use_conservation})
        self.train_genome = Genome(gcfg)
        val_cfg = GenomeConfig(**{**asdict(gcfg), "split": cfg.val_split,
                                  "sampling": "uniform", "rc_augment": False})
        val_cfg.conservation = gcfg.conservation
        self.val_genome = Genome(val_cfg)
        # Read off the track rather than assuming multiz100way, so a chr21+chr22
        # pilot built from a subset of species blinds by the right fraction.
        self.n_species = (
            self.train_genome.msa.n_species(self.train_genome.chroms[0])
            if self.train_genome.msa is not None else None)

        self.step = 0
        self.corpus_sha256 = corpus_fingerprint(gcfg.corpus)
        # One identity per run, carried by every checkpoint, so the run record
        # and the workstation copies of a multi-job run can be told apart from
        # a different run that happens to share an --out directory name.
        self.run_id = uuid.uuid4().hex
        self._train_hours = 0.0
        self._resumed_step: int | None = None
        self.rng = np.random.default_rng(cfg.seed)
        self.trng = torch.Generator(device=self.dev).manual_seed(cfg.seed)
        # Two clocks. t0 is the run's cumulative clock: resume() moves it back
        # by the checkpoint's elapsed time, so it spans allocations but not the
        # queue gaps between them. alloc_t0 is this allocation's clock, the one
        # --max-hours guards. Checking the walltime against t0 charged every
        # earlier job to the replacement, which then paused after one step.
        self.t0 = self.alloc_t0 = time.time()
        self._last_ckpt = time.time()
        self._stop = False
        # SIGTERM is what SLURM sends before SIGKILL. Catch it, checkpoint, exit
        # cleanly: this is what turns a walltime kill into a resumable pause.
        signal.signal(signal.SIGTERM, self._on_term)
        signal.signal(signal.SIGINT, self._on_term)

    def _on_term(self, *_):
        print("\n[signal] received — checkpointing and stopping", flush=True)
        self._stop = True

    def _lr_lambda(self, step: int) -> float:
        if step < self.cfg.warmup:
            return (step + 1) / self.cfg.warmup
        prog = (step - self.cfg.warmup) / max(1, self.cfg.steps - self.cfg.warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))      # cosine decay

    # ── one step ─────────────────────────────────────────────────────────────
    def _batch(self, genome: Genome, rng):
        """(tokens, weights, padded, profile) on the device. `padded` is read
        from the CPU copy, where it is free, so the model can skip the padding
        mask. profile is None unless an MSA track is configured."""
        out = genome.sample(self.cfg.batch_size, rng)
        t, w = out[0], out[1]
        pr = out[2] if len(out) > 2 else None
        padded = bool((t == PAD_TOKEN).any())
        t, w = torch.from_numpy(t), torch.from_numpy(w)
        pr = torch.from_numpy(pr) if pr is not None else None
        if self.dev == "cuda":
            # A copy from pageable memory blocks the host until every kernel
            # already queued has run, so the CPU could not sample batch n+1
            # while the GPU trains on batch n. Pinned + non_blocking queues the
            # copy behind that work instead.
            t, w = t.pin_memory(), w.pin_memory()
            if pr is not None:
                pr = pr.pin_memory()
        return (t.to(self.dev, non_blocking=True),
                w.to(self.dev, non_blocking=True), padded,
                pr.to(self.dev, non_blocking=True) if pr is not None else None)

    def train_step(self) -> torch.Tensor:
        """One optimiser step. Returns the loss as a 0-d tensor still on the
        device: reading it here (`.item()`) would sync with the GPU every step,
        so run() reads it once per log_every steps instead."""
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        total = torch.zeros((), device=self.dev)
        for _ in range(self.cfg.accum):
            tokens, weights, padded, profile = self._batch(self.train_genome,
                                                           self.rng)
            inputs, targets = mask_tokens(tokens, self.trng, self.cfg.mask_prob)
            profile = blind_masked_columns(profile, targets, self.n_species)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                logits = self.model.logits(inputs, padded, profile)
                loss = weighted_mlm_loss(
                    logits, targets,
                    weights if self.cfg.use_conservation else None)
            (loss / self.cfg.accum).backward()
            total += loss.detach()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        self.opt.step()
        self.sched.step()
        return total / self.cfg.accum

    @torch.no_grad()
    def validate(self) -> dict:
        """Held-out-chromosome loss. Always UNWEIGHTED, so the weighted and
        uniform arms are measured on the same ruler."""
        self.model.eval()
        rng = np.random.default_rng(12345)       # fixed: same windows every time
        trng = torch.Generator(device=self.dev).manual_seed(12345)
        losses = []
        for _ in range(self.cfg.val_batches):
            tokens, _, padded, profile = self._batch(self.val_genome, rng)
            inputs, targets = mask_tokens(tokens, trng, self.cfg.mask_prob)
            profile = blind_masked_columns(profile, targets, self.n_species)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                loss = weighted_mlm_loss(
                    self.model.logits(inputs, padded, profile), targets, None)
            losses.append(loss.item())
        val = float(np.mean(losses))
        return {"val_loss": val, "val_ppl": math.exp(val),
                "vs_random": val - LN4}          # negative = better than chance

    # ── checkpoints ──────────────────────────────────────────────────────────
    def save(self, tag: str = "last", status: str = RUNNING) -> Path:
        elapsed = time.time() - self.t0
        self._train_hours = elapsed / 3600
        p = self.out / f"ckpt_{tag}.pt"
        tmp = p.with_suffix(".pt.tmp")
        ck = {
            "cfg": asdict(self.cfg.model),
            "state": self.model.state_dict(),
            "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict(),
            "step": self.step,
            "np_rng": self.rng.bit_generator.state,
            "torch_rng": self.trng.get_state(),
            # The global stream too: dropout draws from it every step, so a
            # resume that restores only self.trng replays different dropout
            # masks and diverges silently from here on.
            "torch_global_rng": torch.get_rng_state(),
            # And the CUDA stream. Dropout on a CUDA tensor draws from the
            # per-device CUDA generator rather than the CPU global one above,
            # so on a GPU a resume that restores only the CPU streams replays
            # different dropout masks and diverges from the step it resumed at.
            "cuda_rng": (torch.cuda.get_rng_state_all()
                         if torch.cuda.is_available() else None),
            "elapsed": elapsed,
            "run_id": self.run_id,
            "status": status,
            "corpus_index_sha256": self.corpus_sha256,
            "train_cfg": asdict(self.cfg),
        }
        # Stage the whole file, force it to disk, then rename over the old one.
        # os.replace alone is atomic in the namespace, but on shared storage a
        # node lost right after it can publish a name whose data never reached
        # the server; fsync first so the rename only ever exposes a complete
        # file, and any failure before it leaves the previous ckpt in place.
        with open(tmp, "wb") as f:
            torch.save(ck, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
        return p

    def resume(self, path: Path | None = None) -> bool:
        p = Path(path) if path else self.out / "ckpt_last.pt"
        if not p.exists():
            # Never fall back to a fresh start: a replacement job pointed at
            # the wrong directory would quietly begin a different run.
            raise ResumeError(f"cannot resume: no checkpoint at {p}")
        try:
            ck = torch.load(p, map_location=self.dev, weights_only=False)
            missing = _CKPT_KEYS - set(ck)
        except Exception as e:      # truncated, not a zip, unpicklable...
            raise ResumeError(f"cannot resume: unusable checkpoint {p}: {e}") from e
        if missing:
            raise ResumeError(f"cannot resume: unusable checkpoint {p}: "
                              f"missing {sorted(missing)}")
        diff = config_differences(ck["train_cfg"], asdict(self.cfg))
        saved_corpus = ck["train_cfg"].get("genome", {}).get("corpus")
        want = ck.get("corpus_index_sha256")
        if want is not None and want != self.corpus_sha256:
            diff.append(f"genome.corpus: {self.cfg.genome.corpus} holds "
                        f"different data from {saved_corpus} (index.json sha256)")
        elif want is None and str(saved_corpus) != str(self.cfg.genome.corpus):
            # An older checkpoint without a fingerprint: the path is all we have.
            diff.append(f"genome.corpus: {saved_corpus} -> {self.cfg.genome.corpus}")
        if diff:
            raise ResumeError(
                f"cannot resume: {p} was trained with a different "
                f"configuration: " + "; ".join(diff))
        self.model.load_state_dict(ck["state"])
        self.opt.load_state_dict(ck["opt"])
        self.sched.load_state_dict(ck["sched"])
        self.step = ck["step"]
        self.rng.bit_generator.state = ck["np_rng"]
        # Both RNG states must be restored as CPU uint8 tensors, whatever device
        # the generator itself lives on. torch.load(map_location="cuda") above
        # moved every tensor in the checkpoint to the GPU, and set_state rejects
        # a non-CPU ByteTensor, so on a GPU node a resume dies here while the
        # same code path is fine on a laptop. Normalise both the same way.
        self.trng.set_state(ck["torch_rng"].cpu().to(torch.uint8))
        if "torch_global_rng" in ck:
            torch.set_rng_state(ck["torch_global_rng"].cpu().to(torch.uint8))
        # Restore the CUDA stream only when this process actually has the same
        # number of devices the checkpoint was written on: set_rng_state_all
        # indexes by device, so a 2-GPU checkpoint resumed on 1 GPU would raise.
        if ck.get("cuda_rng") is not None and torch.cuda.is_available():
            states = [t.cpu().to(torch.uint8) for t in ck["cuda_rng"]]
            if len(states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(states)
            else:
                print(f"WARNING: checkpoint has {len(states)} CUDA RNG states "
                      f"but this host has {torch.cuda.device_count()} GPUs: "
                      f"restoring device 0 only, dropout will not replay "
                      f"bit-exactly", flush=True)
                torch.cuda.set_rng_state(states[0], 0)
        self.t0 = time.time() - ck.get("elapsed", 0.0)
        # Checkpoints written before run ids existed keep the fresh id drawn in
        # __init__, which every later checkpoint of this run then carries.
        self.run_id = ck.get("run_id") or self.run_id
        self._train_hours = ck.get("elapsed", 0.0) / 3600
        self._resumed_step = self.step
        print(f"✓ resumed from {p} at step {self.step} "
              f"({ck.get('elapsed', 0) / 3600:.2f}h elapsed)", flush=True)
        return True

    # ── the loop ─────────────────────────────────────────────────────────────
    def run(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "config.json").write_text(json.dumps(asdict(self.cfg),
                                                         indent=2, default=str))
        self._write_record(RUNNING)
        if self._resumed_step is not None:
            self._truncate_metrics(self._resumed_step)
        log = (self.out / "metrics.jsonl").open("a")
        window, tic = [], time.time()

        interval = self.cfg.snapshot_every_steps
        while self.step < self.cfg.steps and not self._stop:
            window.append(self.train_step())
            self.step += 1

            if self.step % self.cfg.log_every == 0:
                dt = time.time() - tic
                sps = self.cfg.log_every / dt
                rec = {
                    "step": self.step,
                    "loss": torch.stack(window).mean().item(),   # the one sync
                    "lr": self.sched.get_last_lr()[0],
                    "steps_per_sec": sps,
                    # tokens/sec is the number the pilot actually needs
                    "tokens_per_sec": sps * self.cfg.batch_size
                                      * self.cfg.genome.window * self.cfg.accum,
                    "hours": (time.time() - self.t0) / 3600,
                }
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n"); log.flush()
                window, tic = [], time.time()

            if self.step % self.cfg.val_every == 0:
                v = self.validate() | {"step": self.step}
                print(json.dumps(v), flush=True)
                log.write(json.dumps(v) + "\n"); log.flush()
                tic = time.time()        # don't bill validation to throughput

            if interval and self.step < self.cfg.steps and self.step % interval == 0:
                self.save(f"step{self.step}")

            if (time.time() - self._last_ckpt) / 60 >= self.cfg.ckpt_every_min:
                self.save("last")
                if not interval:
                    self.save(f"step{self.step}")
                self._last_ckpt = time.time()
                print(f"[ckpt] step {self.step}", flush=True)

            if (self.cfg.max_hours and
                    (time.time() - self.alloc_t0) / 3600 >= self.cfg.max_hours):
                print("[walltime] budget reached, stopping cleanly", flush=True)
                break

            # Deterministic mid-run stop, for the stage-6 resume gate. It leaves
            # cfg.steps alone, so the LR schedule is identical to an
            # uninterrupted run, which is what makes the comparison valid.
            if self.cfg.stop_at and self.step >= self.cfg.stop_at:
                print(f"[stop-at] reached step {self.step}, stopping cleanly",
                      flush=True)
                break

        # A pause (walltime, SIGTERM, --stop-at) and a completed schedule look
        # the same from the step count alone when --steps is unknown to the
        # reader, so the outcome is written down explicitly.
        outcome = COMPLETE if self.step >= self.cfg.steps else PAUSED
        self.save("last", outcome)
        if outcome == COMPLETE:
            self.save("final", outcome)
        elif not interval:
            self.save(f"step{self.step}", outcome)
        self._write_record(outcome)
        v = self.validate()
        end = {"done": True, "outcome": outcome, "step": self.step,
               "train_hours": self._train_hours, **v}
        print(json.dumps(end), flush=True)
        log.write(json.dumps(end) + "\n")
        log.close()

    def _truncate_metrics(self, step: int) -> None:
        """Drop records past the restored step, and the earlier job's pause
        record. After an abrupt stop the log runs ahead of the newest
        surviving checkpoint, and the steps between are about to be retrained
        along a different trajectory; keeping both would give the learning
        curve two values for the same step. A pause record left mid-log would
        read as the run's end to anything taking the last `done` line; the
        pause itself stays recorded in run.json and the job's log."""
        p = self.out / "metrics.jsonl"
        if not p.exists():
            return
        lines = p.read_text().splitlines()
        keep = []
        for l in lines:
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("step", 0) <= step and r.get("outcome") != PAUSED:
                keep.append(l)
        if len(keep) < len(lines):
            print(f"[resume] dropped {len(lines) - len(keep)} metrics records "
                  f"past step {step} or marking a pause", flush=True)
            write_atomic(p, "".join(l + "\n" for l in keep))

    def _write_record(self, status: str) -> None:
        """run.json: what the run is and where it stands, for the operator
        deciding whether to resubmit and for the backup of the checkpoint."""
        write_atomic(self.out / "run.json", json.dumps({
            "run_id": self.run_id,
            "status": status,             # RUNNING | PAUSED | COMPLETE
            "step": self.step,
            "steps": self.cfg.steps,
            "train_hours": self._train_hours,
            "checkpoint": "ckpt_last.pt",
            "final_checkpoint": "ckpt_final.pt" if status == COMPLETE else None,
        }, indent=2) + "\n")


def _load_train_config(path: str | Path) -> TrainConfig:
    """TrainConfig from JSON, rebuilding the nested dataclasses by hand.

    TrainConfig(**json) leaves cfg.model and cfg.genome as plain dicts, so the
    first cfg.model.hidden raises AttributeError. json.loads gives no hint of
    the dataclass types, so each nesting level is reconstructed explicitly.
    """
    return train_config_from_dict(json.loads(Path(path).read_text()))


def train_config_from_dict(raw: dict) -> TrainConfig:
    """TrainConfig from a plain dict: a --config JSON or a checkpoint's
    `train_cfg`, both written by asdict()."""
    raw = dict(raw)
    if isinstance(raw.get("model"), dict):
        raw["model"] = ModelConfig(**raw["model"])
    if isinstance(raw.get("genome"), dict):
        g = dict(raw["genome"])
        if isinstance(g.get("conservation"), dict):
            g["conservation"] = ConservationConfig(**g["conservation"])
        raw["genome"] = GenomeConfig(**g)
    return TrainConfig(**raw)

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/dev")
    ap.add_argument("--config", help="JSON overriding any TrainConfig field")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--window", type=int)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--hidden", type=int, help="model width; pilot sweeps this")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--stop-at", type=int,
                    help="stop cleanly at this step without changing the LR "
                         "schedule; used by the resume gate")
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--sampling", choices=["uniform", "conserved"])
    ap.add_argument("--no-conservation", action="store_true",
                    help="uniform loss weights, the control arm")
    ap.add_argument("--no-rc-augment", action="store_true",
                    help="turn off reverse-complement augmentation (experiment 5)")
    ap.add_argument("--repeat-weight", type=float,
                    help="the un-ablated GPN-Star constant. 0.1 default, 1.0 off")
    ap.add_argument("--msa", default=None, metavar="DIR",
                    help="MSA track root (rung 5). Feeds the column profile as "
                         "an extra input; sequence-only arms leave it unset")
    ap.add_argument("--resume", nargs="?", const="auto", default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny model, 50 steps, chr21/22 only")
    args = ap.parse_args(argv)

    cfg = _load_train_config(args.config) if args.config else TrainConfig()

    if args.smoke:
        cfg.steps, cfg.batch_size, cfg.warmup = 50, 4, 5
        cfg.log_every, cfg.val_every, cfg.val_batches = 10, 25, 2
        cfg.ckpt_every_min = 0.0          # checkpoint every step, so resume is testable
        cfg.model = ModelConfig(hidden=128, layers=2, heads=4, ffn=256, max_len=512)
        cfg.genome.window = 256
        # data/corpus_mini is built with --limit-chroms chr21 chr22, so the
        # 22-chromosome train split does not exist in it. Train on chr21 (the
        # "val" split) and validate on chr22 (the "test" split): the two are
        # still different chromosomes, which is all the smoke run needs. This is
        # what the --smoke help text means by "chr21/22 only".
        cfg.genome.split, cfg.val_split = "val", "test"

    for k, attr in (("steps", "steps"), ("batch_size", "batch_size"),
                    ("seed", "seed"), ("max_hours", "max_hours"),
                    ("stop_at", "stop_at")):
        if getattr(args, k) is not None:
            setattr(cfg, attr, getattr(args, k))
    if args.msa:
        cfg.genome.msa = args.msa
        # The projection only exists when the model is built with it, so the
        # data flag and the architecture flag must not be set separately.
        cfg.model.msa_input = True
    if args.window:
        cfg.genome.window = args.window
    # The position embedding is a learned table of max_len rows, so a window
    # wider than it dies at the first forward pass (model.embed bounds-checks
    # it). Grow the table to match, from cfg.genome.window so a window set in
    # the config file is covered too, not just --window. max() not assignment:
    # a smaller window must never shrink the table below a resumed
    # checkpoint's shape.
    cfg.model.max_len = max(cfg.model.max_len, cfg.genome.window)

    if args.layers:   cfg.model.layers = args.layers
    if args.hidden:
        cfg.model.hidden = args.hidden
        cfg.model.ffn = 4 * args.hidden      # keep the 4x FFN ratio
    if args.corpus:   cfg.genome.corpus = args.corpus
    if args.sampling: cfg.genome.sampling = args.sampling
    if args.no_conservation: cfg.use_conservation = False
    if args.no_rc_augment:   cfg.genome.rc_augment = False
    if args.repeat_weight is not None:
        cfg.genome.conservation.repeat_weight = args.repeat_weight

    # The LR schedule is a cosine over cfg.steps, so an unreachable --steps
    # paired with --max-hours means the run ends in the flat top of the cosine
    # and trains at constant peak LR, never annealing. That is correct for a
    # throughput pilot (equal wall clock for every arm) and wrong for anything
    # whose loss you intend to read. The pilot did this deliberately; say so out
    # loud, because the lr column in metrics.jsonl looks fine either way.
    if cfg.max_hours:
        reachable = cfg.max_hours * 3600 * 6.0        # ~6 steps/s, generous
        if cfg.steps > 20 * reachable:
            print(f"WARNING: --steps {cfg.steps} is unreachable inside "
                  f"--max-hours {cfg.max_hours}; the cosine will not decay and "
                  f"this run trains at constant peak LR. Fine for a throughput "
                  f"pilot, wrong if you plan to compare losses. Pass a --steps "
                  f"you can actually reach (~{int(reachable)}).", flush=True)

    t = Trainer(cfg, Path(args.out))
    if args.resume:
        try:
            t.resume(None if args.resume == "auto" else Path(args.resume))
        except ResumeError as e:
            raise SystemExit(f"ERROR: {e}") from None
    t.run()


if __name__ == "__main__":
    main()
