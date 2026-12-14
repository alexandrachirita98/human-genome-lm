"""Pretraining across allocations, through the training command itself.

Every test drives `dnalm.pretrain.main(argv)`, the same entry point `run.sh
pretrain` execs, and reads only what it leaves on disk: checkpoints, the run
record and metrics.jsonl. A synthetic two-chromosome corpus keeps the tests
independent of data/ (the smoke corpus needs the phyloP bigWig otherwise).
"""
from __future__ import annotations

import json
import shutil
import time

import numpy as np
import pytest
import torch

from dnalm import pretrain


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("corpus")
    rng = np.random.default_rng(0)
    chroms = {}
    for c in ("chr21", "chr22"):
        n = 50_000
        (root / f"{c}.u8").write_bytes(
            rng.integers(0, 4, n, dtype=np.uint8).tobytes())
        chroms[c] = {"path": f"{c}.u8", "length": n, "n_frac": 0.0,
                     "repeat_frac": 0.0, "gc_frac": 0.5}
    (root / "index.json").write_text(json.dumps(
        {"vocab_size": 11, "mask_token": 5, "pad_token": 10, "chroms": chroms}))
    return root


def train(corpus, out, *extra):
    """One allocation of the smoke run: tiny model, conservation off."""
    pretrain.main(["--smoke", "--no-conservation", "--corpus", str(corpus),
                   "--out", str(out), *map(str, extra)])


def records(out):
    return [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines()]


def test_resume_without_a_checkpoint_fails_before_writing_metadata(corpus, tmp_path):
    out = tmp_path / "run"
    with pytest.raises(SystemExit, match="ckpt_last.pt"):
        train(corpus, out, "--resume")
    assert not (out / "config.json").exists()
    assert not (out / "metrics.jsonl").exists()
    assert not (out / "ckpt_last.pt").exists()


def snapshot(out):
    return {p.name: p.read_bytes() for p in sorted(out.iterdir()) if p.is_file()}


def test_resume_from_a_truncated_checkpoint_fails_and_changes_nothing(corpus, tmp_path):
    out = tmp_path / "run"
    train(corpus, out, "--stop-at", 5)
    ck = out / "ckpt_last.pt"
    ck.write_bytes(ck.read_bytes()[:1000])
    before = snapshot(out)
    with pytest.raises(SystemExit, match="unusable"):
        train(corpus, out, "--resume")
    assert snapshot(out) == before


def test_resume_with_a_different_schedule_fails_and_changes_nothing(corpus, tmp_path):
    out = tmp_path / "run"
    train(corpus, out, "--steps", 30, "--stop-at", 5)
    before = snapshot(out)
    with pytest.raises(SystemExit, match="steps"):
        train(corpus, out, "--steps", 40, "--resume")
    assert snapshot(out) == before


def saved_step(out, tag="last"):
    return torch.load(out / f"ckpt_{tag}.pt", map_location="cpu",
                      weights_only=False)["step"]


def test_next_allocation_advances_after_the_previous_one_exhausted_its_allowance(
        corpus, tmp_path, capsys):
    # ~1.8 s per allocation: several smoke steps, nowhere near --steps.
    out, allowance = tmp_path / "run", ("--steps", 100_000, "--max-hours", 0.0005)
    train(corpus, out, *allowance)
    first = saved_step(out)
    assert 0 < first < 100_000
    capsys.readouterr()

    train(corpus, out, *allowance, "--resume")
    log = capsys.readouterr().out
    assert f"resumed from {out / 'ckpt_last.pt'} at step {first}" in log
    # The old code charged the first allocation's time to this one, so it
    # stopped after a single step.
    assert saved_step(out) > first + 2


def run_record(out):
    return json.loads((out / "run.json").read_text())


def test_run_record_separates_pause_from_completion_across_allocations(
        corpus, tmp_path):
    out = tmp_path / "run"
    train(corpus, out, "--steps", 12, "--stop-at", 6)
    paused = run_record(out)
    assert (paused["status"], paused["step"], paused["steps"]) == ("paused", 6, 12)
    assert paused["final_checkpoint"] is None
    assert not (out / "ckpt_final.pt").exists()

    time.sleep(2.0)                       # the queue gap between two jobs
    t = time.time()
    train(corpus, out, "--steps", 12, "--resume")
    second_job = time.time() - t

    done = run_record(out)
    assert (done["status"], done["step"]) == ("complete", 12)
    assert done["run_id"] == paused["run_id"]
    assert done["final_checkpoint"] == "ckpt_final.pt"
    assert saved_step(out, "final") == 12
    # Cumulative training time grows by this job only, never the gap.
    assert 0 < (done["train_hours"] - paused["train_hours"]) * 3600 < second_job

    # The pause is history in run.json; left in the log it would be an end
    # record mid-curve that every reader of metrics.jsonl must skip.
    ends = [(r["outcome"], r["step"]) for r in records(out) if "outcome" in r]
    assert ends == [("complete", 12)]


def test_resume_from_behind_the_log_keeps_only_the_surviving_trajectory(
        corpus, tmp_path):
    # An abrupt stop: the log reached step 20, the newest checkpoint that
    # survived is step 10. (--smoke logs every 10 steps, checkpoints every step.)
    out = tmp_path / "run"
    train(corpus, out, "--steps", 40, "--stop-at", 20)
    (out / "ckpt_last.pt").write_bytes((out / "ckpt_step10.pt").read_bytes())

    train(corpus, out, "--steps", 40, "--resume")

    logged = [r["step"] for r in records(out) if "loss" in r]
    assert logged == [10, 20, 30, 40]
    ends = [(r["outcome"], r["step"]) for r in records(out) if "outcome" in r]
    assert ends == [("complete", 40)]


def test_a_failed_checkpoint_write_leaves_the_previous_one_usable(corpus, tmp_path):
    out = tmp_path / "run"
    train(corpus, out, "--steps", 30, "--stop-at", 5)
    # The next write of ckpt_last.pt cannot complete: its staging path is taken.
    (out / "ckpt_last.pt.tmp").mkdir()
    with pytest.raises(OSError):
        train(corpus, out, "--steps", 30, "--resume")
    assert saved_step(out) == 5

    (out / "ckpt_last.pt.tmp").rmdir()
    train(corpus, out, "--steps", 30, "--resume")
    assert saved_step(out) == 30


def test_resume_accepts_a_relocated_copy_of_the_same_corpus_only(corpus, tmp_path):
    # A workstation restore reads the same data from a different path.
    out = tmp_path / "run"
    train(corpus, out, "--steps", 12, "--stop-at", 6)
    moved = tmp_path / "elsewhere"
    shutil.copytree(corpus, moved)
    other = tmp_path / "other"
    shutil.copytree(corpus, other)
    (other / "chr21.u8").write_bytes(bytes(50_000))
    index = json.loads((other / "index.json").read_text())
    index["chroms"]["chr21"]["n_frac"] = 0.5        # different data, new index
    (other / "index.json").write_text(json.dumps(index))

    with pytest.raises(SystemExit, match="corpus"):
        train(other, out, "--steps", 12, "--resume")
    train(moved, out, "--steps", 12, "--resume")
    assert saved_step(out) == 12


def test_curve_snapshots_follow_fixed_steps_across_pauses(corpus, tmp_path):
    out = tmp_path / "run"
    config = tmp_path / "curve.json"
    config.write_text(json.dumps({"snapshot_every_steps": 4}))
    args = ("--config", config, "--steps", 12)
    train(corpus, out, *args, "--stop-at", 6)
    assert saved_step(out) == 6
    assert {p.name for p in out.glob("ckpt_step*.pt")} == {"ckpt_step4.pt"}

    train(corpus, out, *args, "--resume")
    assert {p.name for p in out.glob("ckpt_step*.pt")} == {
        "ckpt_step4.pt", "ckpt_step8.pt"}
    assert [saved_step(out, tag) for tag in ("step4", "step8", "final")] == [4, 8, 12]
