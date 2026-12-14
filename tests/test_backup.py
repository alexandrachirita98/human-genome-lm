"""Workstation backup and restore of pretraining resume checkpoints.

A local directory stands in for the cluster's shared storage: the transfer
goes through the same LocalTransport seam an SSH source would, so every
failure path below runs without contacting the cluster.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from dnalm import backup
from dnalm import pretrain as pretrain_module

REPO = Path(__file__).resolve().parents[1]
HOUR = 3600.0


def write_ckpt(run: Path, step: int, elapsed_h: float, steps: int = 1000,
               status: str = "running", **train_cfg) -> None:
    """A checkpoint with the keys pretrain.Trainer.save writes that backup reads."""
    run.mkdir(parents=True, exist_ok=True)
    torch.save({"step": step, "elapsed": elapsed_h * HOUR, "status": status,
                "state": {"w": torch.full((4,), float(step))},
                "train_cfg": {"steps": steps, "stop_at": 0,
                              "genome": {"corpus": "data/corpus"}, **train_cfg}},
               run / "ckpt_last.pt")


def push(run: Path, dest: Path, **kw):
    return backup.push(backup.LocalTransport(), str(run), dest, **kw)


def test_first_copy_is_published_with_its_recovery_point(tmp_path):
    run, dest = tmp_path / "shared/runs/main", tmp_path / "ws"
    write_ckpt(run, step=120, elapsed_h=0.5)

    res = push(run, dest)

    assert res.published
    rp = backup.recovery_point(dest)
    assert (rp.step, rp.elapsed_hours) == (120, 0.5)
    assert rp.copied_at                       # wall time of the successful copy
    manifest = json.loads((dest / rp.copy / "manifest.json").read_text())
    assert manifest["train_cfg"]["steps"] == 1000     # identifies the config


def test_copy_records_the_data_it_was_trained_on(tmp_path):
    root = tmp_path / "shared"
    run, dest = root / "runs/main", tmp_path / "ws"
    (root / "data/corpus").mkdir(parents=True)
    (root / "data/corpus/index.json").write_text('{"chroms": {}}')
    write_ckpt(run, step=10, elapsed_h=0.1)

    push(run, dest)

    rp = backup.recovery_point(dest)
    manifest = json.loads((dest / rp.copy / "manifest.json").read_text())
    assert manifest["corpus_index_sha256"] == backup.LocalTransport().sha256(
        str(root / "data/corpus/index.json"))


def test_copy_waits_for_two_more_training_hours(tmp_path):
    run, dest = tmp_path / "run", tmp_path / "ws"
    write_ckpt(run, step=100, elapsed_h=1.0)
    push(run, dest)

    write_ckpt(run, step=200, elapsed_h=2.5)       # only 1.5 h of training later
    assert not push(run, dest).published
    assert backup.recovery_point(dest).step == 100

    write_ckpt(run, step=300, elapsed_h=3.0)       # 2 h of training later
    assert push(run, dest).published
    assert backup.recovery_point(dest).step == 300


def test_clean_pause_is_copied_early_with_force(tmp_path):
    run, dest = tmp_path / "run", tmp_path / "ws"
    write_ckpt(run, step=100, elapsed_h=1.0)
    push(run, dest)
    write_ckpt(run, step=150, elapsed_h=1.5)

    assert push(run, dest, force=True).published
    assert backup.recovery_point(dest).step == 150


def test_clean_pause_is_copied_without_force(tmp_path):
    run, dest = tmp_path / "run", tmp_path / "ws"
    write_ckpt(run, step=100, elapsed_h=1.0)
    push(run, dest)
    write_ckpt(run, step=130, elapsed_h=1.2)         # a periodic checkpoint
    assert not push(run, dest).published

    write_ckpt(run, step=150, elapsed_h=1.5, status="paused")

    assert push(run, dest).published
    assert backup.recovery_point(dest).step == 150


def test_completion_is_copied_without_waiting(tmp_path):
    run, dest = tmp_path / "run", tmp_path / "ws"
    write_ckpt(run, step=900, elapsed_h=1.0, steps=1000)
    push(run, dest)
    write_ckpt(run, step=1000, elapsed_h=1.2, steps=1000)

    assert push(run, dest).published
    assert backup.recovery_point(dest).step == 1000


def test_unchanged_checkpoint_is_not_copied_again(tmp_path):
    run, dest = tmp_path / "run", tmp_path / "ws"
    write_ckpt(run, step=100, elapsed_h=1.0)
    push(run, dest)

    res = push(run, dest, force=True)
    assert not res.published and "unchanged" in res.reason


def test_two_newest_verified_copies_are_retained(tmp_path):
    run, dest = tmp_path / "run", tmp_path / "ws"
    for step, h in ((100, 0.0), (200, 2.0), (300, 4.0)):
        write_ckpt(run, step=step, elapsed_h=h)
        assert push(run, dest).published

    assert [c.step for c in backup.copies(dest)] == [300, 200]
    assert backup.recovery_point(dest).step == 300


class TruncatingTransport(backup.LocalTransport):
    """The transfer dies half way: the staged file is short of the source."""
    def fetch(self, src, dst):
        data = Path(src).read_bytes()
        Path(dst).write_bytes(data[: len(data) // 2])
        raise backup.TransferError("connection reset")


class SilentlyCorruptTransport(backup.LocalTransport):
    """The transfer 'succeeds' but the bytes differ: only the hash catches it."""
    def fetch(self, src, dst):
        super().fetch(src, dst)
        with open(dst, "r+b") as f:
            f.seek(-1, os.SEEK_END)
            b = f.read(1)
            f.seek(-1, os.SEEK_END)
            f.write(bytes([b[0] ^ 0xFF]))


class UnreachableTransport(backup.LocalTransport):
    def sha256(self, path):
        raise backup.TransferError("ssh: connect to host: No route to host")


@pytest.mark.parametrize("transport", [TruncatingTransport(),
                                       SilentlyCorruptTransport(),
                                       UnreachableTransport()],
                         ids=["interrupted", "corrupt", "unreachable"])
def test_failed_transfer_keeps_last_verified_copy(tmp_path, transport):
    run, dest = tmp_path / "run", tmp_path / "ws"
    for step, h in ((100, 0.0), (200, 2.0), (300, 4.0)):    # rotation happened
        write_ckpt(run, step=step, elapsed_h=h)
        push(run, dest)
    before = backup.recovery_point(dest)

    write_ckpt(run, step=400, elapsed_h=6.0)
    with pytest.raises(backup.TransferError):
        backup.push(transport, str(run), dest)

    assert backup.recovery_point(dest) == before
    assert [c.step for c in backup.copies(dest)] == [300, 200]
    assert sorted(p.name for p in dest.iterdir()) == sorted(
        [c.copy for c in backup.copies(dest)] + ["recovery_point.json"])

    assert push(run, dest).published               # and the next one recovers
    assert backup.recovery_point(dest).step == 400


def test_restore_refuses_a_non_empty_run_directory(tmp_path):
    run, dest = tmp_path / "run", tmp_path / "ws"
    write_ckpt(run, step=100, elapsed_h=0.0)
    push(run, dest)
    out = tmp_path / "restored"
    out.mkdir()
    (out / "metrics.jsonl").write_text("{}\n")

    with pytest.raises(backup.RestoreError, match="not empty"):
        backup.restore(dest, out)


def test_restore_refuses_different_data(tmp_path):
    root = tmp_path / "shared"
    run, dest = root / "runs/main", tmp_path / "ws"
    (root / "data/corpus").mkdir(parents=True)
    (root / "data/corpus/index.json").write_text('{"chroms": {"chr1": 1}}')
    write_ckpt(run, step=100, elapsed_h=0.0)
    push(run, dest)
    other = tmp_path / "other_corpus"
    other.mkdir()
    (other / "index.json").write_text('{"chroms": {"chr1": 2}}')

    with pytest.raises(backup.RestoreError, match="corpus"):
        backup.restore(dest, tmp_path / "restored", corpus=other)


def test_restore_refuses_a_copy_damaged_on_the_workstation(tmp_path):
    run, dest = tmp_path / "run", tmp_path / "ws"
    write_ckpt(run, step=100, elapsed_h=0.0)
    push(run, dest)
    ck = dest / backup.recovery_point(dest).copy / "ckpt_last.pt"
    ck.write_bytes(ck.read_bytes()[:-8])

    with pytest.raises(backup.RestoreError, match="sha256"):
        backup.restore(dest, tmp_path / "restored")


def test_restore_leaves_allocation_settings_to_the_next_job(tmp_path):
    # The copied job ran with a 2.5 h walltime net, a resume-gate stop and a
    # drill checkpoint cadence; none of them describes the job that resumes.
    run, dest = tmp_path / "run", tmp_path / "ws"
    write_ckpt(run, step=100, elapsed_h=0.0, max_hours=2.5, stop_at=6,
               ckpt_every_min=1.0, snapshot_every_steps=200)
    push(run, dest)
    out = tmp_path / "restored"

    backup.restore(dest, out)

    cfg = pretrain_module._load_train_config(out / "config.json")
    assert (cfg.max_hours, cfg.stop_at, cfg.ckpt_every_min) == (0.0, 0, 30.0)
    assert cfg.steps == 1000                         # the run itself is kept
    assert cfg.snapshot_every_steps == 200


def test_restore_refuses_a_learning_curve_damaged_on_the_workstation(tmp_path):
    run, dest = tmp_path / "run", tmp_path / "ws"
    write_ckpt(run, step=100, elapsed_h=0.0)
    (run / "metrics.jsonl").write_text('{"step": 50, "loss": 1.3}\n')
    push(run, dest)
    m = dest / backup.recovery_point(dest).copy / "metrics.jsonl"
    m.write_text('{"step": 50, "loss": 0.1}\n')

    with pytest.raises(backup.RestoreError, match="sha256"):
        backup.restore(dest, tmp_path / "restored")
    assert not (tmp_path / "restored").exists()


# ── restore drill: the normal training command continues from the copy ──────
def tiny_corpus(root: Path) -> Path:
    """Two random chromosomes in the build_corpus.py layout, so the drill
    needs no downloaded data."""
    root.mkdir(parents=True)
    rng = np.random.default_rng(0)
    chroms = {}
    for c in ("chr21", "chr22"):
        rng.integers(0, 4, 50_000, dtype=np.uint8).tofile(root / f"{c}.u8")
        chroms[c] = {"path": f"{c}.u8", "length": 50_000}
    (root / "index.json").write_text(json.dumps(
        {"vocab_size": 11, "mask_token": 5, "pad_token": 10, "chroms": chroms}))
    return root


def pretrain(*args):
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    subprocess.run([sys.executable, "-m", "dnalm.pretrain", *map(str, args)],
                   cwd=REPO, env=env, check=True, capture_output=True)


def test_restored_copy_continues_one_learning_curve(tmp_path):
    # --smoke logs every 10 steps and validates every 25.
    corpus = tiny_corpus(tmp_path / "shared/data/corpus")
    run, dest = tmp_path / "shared/runs/main", tmp_path / "ws"
    pretrain("--smoke", "--no-conservation", "--corpus", corpus,
             "--steps", 40, "--stop-at", 20, "--out", run)
    push(run, dest)
    assert backup.recovery_point(dest).step == 20

    out = tmp_path / "ws_run"                  # clean, nothing from the original
    backup.restore(dest, out, corpus=corpus)
    pretrain("--config", out / "config.json", "--out", out, "--resume")

    ck = torch.load(out / "ckpt_last.pt", map_location="cpu", weights_only=False)
    assert ck["step"] == 40
    recs = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in recs if "loss" in r] == [10, 20, 30, 40]
    assert [(r["outcome"], r["step"]) for r in recs if "outcome" in r] == [
        ("complete", 40)]
