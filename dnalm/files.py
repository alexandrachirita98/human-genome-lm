"""File helpers shared by training, backup and fine-tuning.

One owner for content hashes and atomic writes, so every record that names a
file by its sha256 (checkpoint copies, corpus fingerprints, fine-tuning run
identities) hashes it the same way.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path


def sha256(path: str | Path) -> str:
    """Hex sha256 of a file's bytes, or of every file under a directory
    (relative names included, so a renamed file changes the hash). Streamed,
    so a multi-GB checkpoint is never held in memory."""
    p, h = Path(path), hashlib.sha256()
    files = sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else [p]
    for f in files:
        if p.is_dir():
            h.update(str(f.relative_to(p)).encode())
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def write_atomic(path: str | Path, text: str) -> None:
    """Replace `path` in one rename: a reader sees the old file or the new
    one, never a half-written one."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
