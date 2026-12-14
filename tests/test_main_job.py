"""Run the batch shell with a stand-in for the cluster's GPU Python."""
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def test_main_job_requires_explicit_continuation_of_the_same_run(tmp_path):
    env_bin = tmp_path / "envs/dnalm/bin"
    env_bin.mkdir(parents=True)
    (env_bin / "activate").write_text('export PATH="$HOME/envs/dnalm/bin:$PATH"')
    python = env_bin / "python"
    python.write_text('#!/bin/bash\nif [[ $1 == -m ]]; then echo "$@"; fi\n')
    python.chmod(0o755)
    for path in ("data/corpus/index.json", "data/raw/phyloP.bw", "data/raw/phastCons.bw"):
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    (tmp_path / "jobs").symlink_to(ROOT / "jobs")

    def launch(mode):
        return subprocess.run(
            ["bash", ROOT / "jobs/main.sh", mode], text=True, capture_output=True,
            env=dict(os.environ, HOME=str(tmp_path), SLURM_SUBMIT_DIR=str(tmp_path),
                     SLURM_JOB_ID="123"))

    command = "-m dnalm.pretrain --config jobs/main.json --out runs/main"
    assert launch("resume").returncode != 0
    # A missing chromosome file must fail during cache warmup, before training.
    assert launch("start").returncode != 0
    (tmp_path / "data/corpus/chr1.u8").touch()
    start = launch("start")
    assert start.returncode == 0, start.stderr
    assert start.stdout.splitlines()[-1] == command
    out = tmp_path / "runs/main"
    out.mkdir(parents=True, exist_ok=True)
    (out / "ckpt_last.pt").write_bytes(b"checkpoint")
    assert launch("start").returncode != 0
    assert launch("resume").stdout.splitlines()[-1] == command + " --resume"

    config = json.loads((ROOT / "jobs/main.json").read_text())
    recipe = json.loads((ROOT / "results/experiment/conservation/config.json").read_text())
    assert config == dict(recipe, steps=800000, snapshot_every_steps=160000,
                          max_hours=11.75, ckpt_every_min=30)
