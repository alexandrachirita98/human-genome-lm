"""Re-measure the validation loss of finished runs on one fixed ruler.

Each run validates on windows of its own training length, so context-4kb's
val loss (4,096-letter windows) cannot be compared with the other arms
(1,024): a longer window gives most masked letters context on both sides and
makes the task easier. This loads each final checkpoint and calls the same
Trainer.validate() the runs used (seed 12345, unweighted, chr21), with the
window, batch size and batch count forced to the shared values.

Control: re-scoring a run reproduces its logged val loss exactly only if it was
trained after 93ddaf8. That commit made mask_tokens draw a random base for
every position, which shifts the seeded mask stream, so older runs were
validated on a different (equally valid) random mask set. On the full val set
(~98k masked letters) that moves the loss by well under 0.001.

    python scripts/revalidate.py runs/exp-baseline runs/exp-context-4kb
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dnalm.pretrain import Trainer, train_config_from_dict   # noqa: E402


def revalidate(run: Path, window: int, batch_size: int, val_batches: int) -> dict:
    ckpt = run / "ckpt_final.pt"
    if not ckpt.exists():
        ckpt = run / "ckpt_last.pt"
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = train_config_from_dict(ck["train_cfg"])
    trained_window = cfg.genome.window
    cfg.genome.window = window
    cfg.batch_size, cfg.val_batches = batch_size, val_batches
    # model.max_len stays at the checkpoint's value so the position table
    # loads; a shorter window only reads its first `window` rows.
    with tempfile.TemporaryDirectory() as tmp:      # Trainer writes config.json
        trainer = Trainer(cfg, Path(tmp))
        trainer.model.load_state_dict(ck["state"])
        v = trainer.validate()
    return {"run": run.name, "checkpoint": ckpt.name, "step": ck["step"],
            "trained_window": trained_window, "val_window": window,
            "val_batch_size": batch_size, "val_batches": val_batches, **v}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--val-batches", type=int, default=20)
    ap.add_argument("--out", type=Path, default=Path("results/revalidate_1024.json"))
    args = ap.parse_args()

    rows = []
    for run in args.runs:
        row = revalidate(run, args.window, args.batch_size, args.val_batches)
        print(json.dumps(row), flush=True)
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
