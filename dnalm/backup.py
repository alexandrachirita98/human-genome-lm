#!/usr/bin/env python3
"""Workstation copies of pretraining resume checkpoints (ADR 0001).

The shared cluster checkpoint is the fast recovery point; this module keeps a
verified copy of it on the workstation's project disk, so a shared-storage
outage still leaves a run that can continue. The workstation PULLS: it is the
side that may be offline, and a pull that never happens leaves nothing half
written on either side.

Run (on the workstation, e.g. from cron every 2 h of wall clock):
  python -m dnalm.backup push    --run '<cluster-alias>:<repo>/runs/main' --dest "$DNALM_BACKUP_DEST"
  (or set DNALM_BACKUP_RUN and DNALM_BACKUP_DEST and omit --run and --dest)
  python -m dnalm.backup push    ... --force       # copy now, whatever is due
  python -m dnalm.backup status  --dest "$DNALM_BACKUP_DEST"
  python -m dnalm.backup restore --dest "$DNALM_BACKUP_DEST" --out runs/main-restored --corpus data/corpus

Workstation layout under --dest:
  step_00012345/{ckpt_last.pt, metrics.jsonl, manifest.json, config.json}
                           two newest kept; metrics.jsonl is the learning
                           curve up to the copy, so a restored run keeps it
  recovery_point.json      the last successful copy: step, time, sha256
  .staging-*/              an in-flight transfer; never read, swept next push
"""
from __future__ import annotations

import argparse
import json
import os
import posixpath
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch

from .files import sha256 as _sha256, write_atomic
from .pretrain import ALLOCATION_FIELDS, COMPLETE, PAUSED, RUNNING, corpus_fingerprint

CKPT = "ckpt_last.pt"
METRICS = "metrics.jsonl"
POINT = "recovery_point.json"
KEEP = 2


class TransferError(RuntimeError):
    """The copy did not arrive intact; the last recovery point still stands."""


class RestoreError(RuntimeError):
    """The copy cannot seed a run with these inputs; nothing was written."""


# ── transports: where the shared checkpoint is read from ────────────────────
class LocalTransport:
    """Source on a mounted filesystem. Also what the tests use as the cluster."""

    def sha256(self, path: str) -> str:
        try:
            return _sha256(Path(path))
        except OSError as e:
            raise TransferError(f"cannot read {path}: {e}") from e

    def exists(self, path: str) -> bool:
        return Path(path).is_file()

    def fetch(self, src: str, dst: Path) -> None:
        try:
            shutil.copyfile(src, dst)
        except OSError as e:
            raise TransferError(f"cannot copy {src}: {e}") from e


class SshTransport:
    """Source on the cluster, reached through the user's own ssh config alias.
    No host or user is ever written into this repo: both come from --run."""

    def __init__(self, host: str):
        self.host = host

    def _ssh(self, *cmd: str) -> str:
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", self.host,
                            " ".join(shlex.quote(c) for c in cmd)],
                           capture_output=True, text=True)
        if r.returncode:
            raise TransferError(f"ssh {self.host}: {r.stderr.strip()}")
        return r.stdout

    def sha256(self, path: str) -> str:
        return self._ssh("sha256sum", "--", path).split()[0]

    def exists(self, path: str) -> bool:
        try:
            self._ssh("test", "-f", path)
            return True
        except TransferError:
            return False

    def fetch(self, src: str, dst: Path) -> None:
        # dst is always a fresh staging file, so there is nothing to resume:
        # the hash check in push() decides whether the copy counts.
        tool = (["rsync", "-q"] if shutil.which("rsync")
                else ["scp", "-q", "-o", "BatchMode=yes"])
        r = subprocess.run([*tool, f"{self.host}:{src}", str(dst)],
                           capture_output=True, text=True)
        if r.returncode:
            raise TransferError(f"{tool[0]} {self.host}:{src}: {r.stderr.strip()}")


def parse_source(spec: str) -> tuple[LocalTransport | SshTransport, str]:
    """`host:path` (scp syntax) is remote; anything else is a local path."""
    host, sep, path = spec.partition(":")
    if sep and host and "/" not in host:
        return SshTransport(host), path
    return LocalTransport(), spec


# ── the workstation copies ──────────────────────────────────────────────────
@dataclass(frozen=True)
class RecoveryPoint:
    step: int
    elapsed_hours: float      # cumulative training time in the checkpoint
    copied_at: str            # UTC time the verified copy was published
    copy: str                 # directory name under --dest
    sha256: str


@dataclass(frozen=True)
class PushResult:
    published: bool
    reason: str
    point: RecoveryPoint | None


def copy_name(step: int) -> str:
    return f"step_{step:08d}"


def recovery_point(dest: Path) -> RecoveryPoint | None:
    p = Path(dest) / POINT
    return RecoveryPoint(**json.loads(p.read_text())) if p.exists() else None


def copies(dest: Path) -> list[RecoveryPoint]:
    """Published copies, newest step first."""
    out = []
    for d in Path(dest).glob("step_*"):
        m = d / "manifest.json"
        if m.exists():
            out.append(RecoveryPoint(**json.loads(m.read_text())["point"]))
    return sorted(out, key=lambda c: c.step, reverse=True)


def push(transport, run: str, dest: Path, *, every_hours: float = 2.0,
         force: bool = False, corpus_index: str | None = None) -> PushResult:
    """Copy the run's shared checkpoint if a copy is due, verify, publish.

    Due: the first copy, `every_hours` of training since the last copy, a
    checkpoint saved at a clean pause or completion, or `force`. Raises
    TransferError on any failed or unverifiable transfer, after removing only
    its own staging directory: published copies and recovery_point.json are
    never touched until the new copy has been verified and renamed into place.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for stale in dest.glob(".staging-*"):     # left by a killed earlier push
        shutil.rmtree(stale, ignore_errors=True)

    src = posixpath.join(run, CKPT)
    last = recovery_point(dest)
    src_sha = transport.sha256(src)
    if last and src_sha == last.sha256:
        return PushResult(False, "unchanged since the last copy", last)

    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=dest))
    try:
        transport.fetch(src, staging / CKPT)
        # Hash the SOURCE again after the copy: pretrain replaces ckpt_last.pt
        # atomically every checkpoint, so a copy that straddles a save is a
        # mix of two files that matches neither hash. Retry next time.
        got = _sha256(staging / CKPT)
        if got != src_sha or transport.sha256(src) != src_sha:
            raise TransferError(f"sha256 mismatch for {src}: the copy is "
                                f"incomplete or the checkpoint changed mid-copy")
        try:
            ck = torch.load(staging / CKPT, map_location="cpu", weights_only=False)
            step, elapsed, train_cfg = ck["step"], ck.get("elapsed", 0.0), ck["train_cfg"]
            status = ck.get("status", RUNNING)
        except Exception as e:                # noqa: BLE001  any unreadable copy
            raise TransferError(f"copied checkpoint does not load: {e}") from e

        if last and step <= last.step:
            return PushResult(False, f"step {step} is not newer than the "
                                     f"copy at step {last.step}", last)
        # A clean pause or completion is due at once (spec: copy after a clean
        # pause). The status is read from the checkpoint itself, the same
        # value pretrain writes to run.json at that save, so it always
        # describes the file being copied, never a later job's "running".
        done = (status in (PAUSED, COMPLETE)
                or step >= train_cfg.get("steps", float("inf")))
        if last and not (force or done or
                         elapsed - last.elapsed_hours * 3600 >= every_hours * 3600):
            return PushResult(False, f"not due: {(elapsed / 3600 - last.elapsed_hours):.2f} h "
                                     f"of training since the last copy", last)

        index = corpus_index or _default_corpus_index(run, train_cfg)
        index_sha = None
        if index and transport.exists(index):
            index_sha = transport.sha256(index)
        else:
            print(f"WARNING: no corpus index at {index}; the copy cannot "
                  f"verify the data on restore", flush=True)

        point = RecoveryPoint(
            step=step, elapsed_hours=elapsed / 3600,
            copied_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            copy=copy_name(step), sha256=src_sha)
        metrics_sha = _fetch_metrics(transport, posixpath.join(run, METRICS),
                                     staging / METRICS)
        (staging / "manifest.json").write_text(json.dumps({
            "point": asdict(point), "train_cfg": train_cfg,
            "corpus": train_cfg.get("genome", {}).get("corpus"),
            "corpus_index_sha256": index_sha,
            "metrics_sha256": metrics_sha}, indent=2, default=str))
        (staging / "config.json").write_text(json.dumps(train_cfg, indent=2,
                                                        default=str))
        final = dest / point.copy
        if final.exists():                    # same step re-copied after a
            shutil.rmtree(final)              # newer one was lost: replace it
        os.rename(staging, final)
        write_atomic(dest / POINT, json.dumps(asdict(point), indent=2))
        for old in copies(dest)[KEEP:]:       # rotate only after publishing
            shutil.rmtree(dest / old.copy, ignore_errors=True)
        return PushResult(True, "published", point)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def restore(dest: Path, out: Path, *, corpus: Path | None = None,
            step: int | None = None) -> Path:
    """Seed a clean run directory from a verified copy.

    Writes `out/ckpt_last.pt`, `out/config.json` and, when the copy has one,
    `out/metrics.jsonl`; continue with the normal training command,
    `./run.sh pretrain --config OUT/config.json --out OUT --resume`, which
    truncates the learning curve to the restored step. The config keeps the
    run's settings but not the copied job's allocation settings (walltime net,
    stop step, checkpoint cadence): the resuming job sets its own. Refuses
    before writing anything if `out` already holds files, if a copied file no
    longer matches its recorded hash, or if `corpus` is not the data the run
    was trained on.
    """
    dest, out = Path(dest), Path(out)
    if out.exists() and any(out.iterdir()):
        raise RestoreError(f"{out} is not empty: restore needs a clean run "
                           f"directory so no file from another run is reused")
    if step is None:
        rp = recovery_point(dest)
        if rp is None:
            raise RestoreError(f"no recovery point in {dest}")
        step = rp.step
    copy = dest / copy_name(step)
    if not (copy / "manifest.json").exists():
        raise RestoreError(f"no copy at step {step} in {dest}; have "
                           f"{[c.step for c in copies(dest)]}")
    manifest = json.loads((copy / "manifest.json").read_text())
    if _sha256(copy / CKPT) != manifest["point"]["sha256"]:
        raise RestoreError(f"{copy / CKPT} fails its sha256 check")
    metrics_sha = manifest.get("metrics_sha256")    # None: copied without one
    if metrics_sha and _sha256(copy / METRICS) != metrics_sha:
        raise RestoreError(f"{copy / METRICS} fails its sha256 check")

    train_cfg = dict(manifest["train_cfg"])
    if corpus is not None:
        want = manifest.get("corpus_index_sha256")
        have = corpus_fingerprint(corpus)
        if want is None:
            print("WARNING: the copy recorded no corpus index; data not "
                  "verified", flush=True)
        elif have != want:
            raise RestoreError(f"corpus {corpus} differs from the one the "
                               f"run was trained on (index.json sha256)")
        train_cfg["genome"] = {**train_cfg.get("genome", {}), "corpus": str(corpus)}
    # Allocation settings belong to the copied job, not to the run: a carried
    # stop_at stops the restored run before its first step, and a carried
    # max_hours holds the next job to the old job's walltime. Dropped, they
    # fall back to TrainConfig's defaults unless the resuming job sets them.
    for k in ALLOCATION_FIELDS:
        train_cfg.pop(k, None)

    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(copy / CKPT, out / CKPT)
    if metrics_sha:
        shutil.copyfile(copy / METRICS, out / METRICS)
    (out / "config.json").write_text(json.dumps(train_cfg, indent=2, default=str))
    print(f"restored step {step} into {out}", flush=True)
    return out / CKPT


# ── helpers ─────────────────────────────────────────────────────────────────
def _fetch_metrics(transport, src: str, dst: Path) -> str | None:
    """Copy the learning curve next to the checkpoint; its sha256, or None if
    the run has none. pretrain appends to metrics.jsonl while it trains, so
    the source is never re-hashed like the checkpoint: the copy may run past
    the checkpoint's step (resume truncates that) and may end in a line still
    being written, which is cut here so every published line parses."""
    if not transport.exists(src):
        print(f"WARNING: no {src}; the copy carries no learning curve", flush=True)
        return None
    transport.fetch(src, dst)
    text = dst.read_text()
    if not text.endswith("\n"):
        text = text[:text.rfind("\n") + 1]
        dst.write_text(text)
    return _sha256(dst)


def _default_corpus_index(run: str, train_cfg: dict) -> str | None:
    """Runs live at <repo>/runs/<name> and a relative corpus path is relative
    to <repo>, the directory jobs cd to before training."""
    corpus = train_cfg.get("genome", {}).get("corpus")
    if not corpus:
        return None
    if not posixpath.isabs(corpus):
        corpus = posixpath.join(posixpath.dirname(posixpath.dirname(
            posixpath.normpath(run))), corpus)
    return posixpath.join(corpus, "index.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    env_dest = os.environ.get("DNALM_BACKUP_DEST")

    p = sub.add_parser("push", help="copy the shared checkpoint if due")
    p.add_argument("--run", default=os.environ.get("DNALM_BACKUP_RUN"),
                   required="DNALM_BACKUP_RUN" not in os.environ,
                   help="[host:]run directory on shared storage")
    p.add_argument("--dest", default=env_dest, required=env_dest is None)
    p.add_argument("--every-hours", type=float, default=2.0,
                   help="hours of TRAINING between copies")
    p.add_argument("--force", action="store_true",
                   help="copy now even if not due (a clean pause is due on its own)")
    p.add_argument("--corpus-index", help="[host:]path of the corpus index.json "
                   "if not <repo>/<train_cfg corpus>/index.json")

    s = sub.add_parser("status", help="print the last successful copy")
    s.add_argument("--dest", default=env_dest, required=env_dest is None)

    r = sub.add_parser("restore", help="seed a clean run directory")
    r.add_argument("--dest", default=env_dest, required=env_dest is None)
    r.add_argument("--out", required=True)
    r.add_argument("--corpus", help="local corpus dir; checked against the copy")
    r.add_argument("--step", type=int, help="default: the recovery point")
    args = ap.parse_args()

    if args.cmd == "push":
        transport, run = parse_source(args.run)
        index = parse_source(args.corpus_index)[1] if args.corpus_index else None
        try:
            res = push(transport, run, Path(args.dest), every_hours=args.every_hours,
                       force=args.force, corpus_index=index)
        except TransferError as e:
            rp = recovery_point(Path(args.dest))
            raise SystemExit(f"transfer failed: {e}\nrecovery point unchanged: "
                             f"{asdict(rp) if rp else 'none'}")
        print(f"{res.reason}: {asdict(res.point) if res.point else 'none'}")
    elif args.cmd == "status":
        rp = recovery_point(Path(args.dest))
        print(json.dumps(asdict(rp), indent=2) if rp else "no copy yet")
        for c in copies(Path(args.dest)):
            print(f"  {c.copy}  {c.elapsed_hours:.2f} h  copied {c.copied_at}")
    else:
        try:
            restore(Path(args.dest), Path(args.out),
                    corpus=Path(args.corpus) if args.corpus else None,
                    step=args.step)
        except RestoreError as e:
            raise SystemExit(f"restore refused: {e}")
        print(f"continue with: ./run.sh pretrain --config {args.out}/config.json "
              f"--out {args.out} --resume")


if __name__ == "__main__":
    main()
