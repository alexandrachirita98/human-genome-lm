"""A bigWig reader that works over plain HTTP range requests.

Why this exists. `pyBigWig` is the right tool for bigWig files, but it can only
open a URL if its C extension was compiled against libcurl, and the wheel that
pip installs usually was not (`pyBigWig.remote == 0`). On a laptop that leaves
two bad options: download 11 GB, or skip the conservation data entirely.

There is a third option. A bigWig is a self-describing indexed binary format,
the UCSC server honours byte ranges, and the parts we need are small:

    header          64 bytes      where everything else lives
    total summary   40 bytes      genome-wide min/max/mean, precomputed
    chrom B+ tree   ~20 KB        name -> (id, length)
    R-tree index    a few KB/node which data blocks cover a query
    data block      ~32 KB        the values themselves, zlib-compressed

So a query for 400 positions reads a handful of kilobytes out of an 11 GB file.
That is the same mechanism `pyBigWig` uses with libcurl; implementing it here
removes the packaging dependency and, more usefully, makes the format legible
instead of magic.

This is a *reader for exploration*, not a replacement for pyBigWig. It is
deliberately not optimised, has no caching beyond the chromosome list, and
costs about one network round trip per tree node. For the training loop the
bigWigs are local files and `pyBigWig` reads them directly.

Reference: Kent et al. (2010), "BigWig and BigBed: enabling browsing of large
distributed datasets", https://doi.org/10.1093/bioinformatics/btq351
and the format tables at https://genome.ucsc.edu/goldenPath/help/bigWig.html
"""
from __future__ import annotations

import struct
import zlib

import numpy as np

from .http import http_range

BIGWIG_MAGIC = 0x888FFC26
BPT_MAGIC = 0x78CA8C91      # the chromosome B+ tree
RTREE_MAGIC = 0x2468ACE0    # the data index

# Section types inside a data block.
BEDGRAPH, VARSTEP, FIXEDSTEP = 1, 2, 3


class RemoteBigWig:
    """Read a bigWig over HTTP, downloading only the bytes a query needs.

    Usage:
        bw = RemoteBigWig(url)
        bw.chroms()["chr22"]              -> (internal_id, length)
        bw.summary()                      -> genome-wide stats, 1 range request
        bw.values("chr22", 20_000_000, 20_000_010)

    Coordinates are 0-based half-open, like BED and like pyBigWig. Positions
    with no data in the file come back as NaN, which is not the same as zero
    and the distinction matters: see the notebook.
    """

    def __init__(self, url: str):
        self.url = url
        raw = http_range(url, 0, 63)
        (magic, self.version, self.zoom_levels, self._chrom_tree_off,
         self._full_data_off, self._full_index_off, self.field_count,
         self.defined_field_count, self._sql_off, self._summary_off,
         self._uncompress_buf_size, _reserved) = struct.unpack("<IHHQQQHHQQIQ", raw)
        if magic != BIGWIG_MAGIC:
            raise ValueError(f"not a bigWig file (magic 0x{magic:08x}): {url}")
        self._chroms: dict[str, tuple[int, int]] | None = None

    # ── metadata ────────────────────────────────────────────────────────────
    def chroms(self) -> dict[str, tuple[int, int]]:
        """{name: (internal id, length)} for every sequence in the file.

        Cached, because the R-tree is indexed by the *internal id*, not the
        name, so every query needs this mapping.
        """
        if self._chroms is None:
            self._chroms = self._read_chrom_tree()
        return self._chroms

    def summary(self) -> dict | None:
        """Genome-wide statistics, computed when the file was written.

        40 bytes. This is why a genome-wide mean phyloP costs one range
        request rather than a pass over 11 GB.
        """
        if not self._summary_off:
            return None
        n, mn, mx, total, total_sq = struct.unpack(
            "<Qdddd", http_range(self.url, self._summary_off, self._summary_off + 39))
        mean = total / n if n else float("nan")
        var = (total_sq - total * total / n) / (n - 1) if n > 1 else float("nan")
        return {"valid_count": n, "min": mn, "max": mx, "mean": mean,
                "std": var ** 0.5 if var == var and var >= 0 else float("nan")}

    # ── the chromosome B+ tree ──────────────────────────────────────────────
    def _read_chrom_tree(self) -> dict[str, tuple[int, int]]:
        off = self._chrom_tree_off
        magic, block_size, key_size, val_size, item_count, _ = struct.unpack(
            "<IIIIQQ", http_range(self.url, off, off + 31))
        if magic != BPT_MAGIC:
            raise ValueError(f"bad chromosome tree magic 0x{magic:08x}")

        # The whole tree is small (~500 names), so one range request beats
        # walking it node by node at a round trip each. Three times the
        # payload size comfortably covers the internal nodes too.
        base = off + 32
        span = max(64 * 1024, item_count * (key_size + val_size) * 3)
        blob = http_range(self.url, base, base + span - 1)

        out: dict[str, tuple[int, int]] = {}

        def walk(node: int) -> None:
            is_leaf, _, count = struct.unpack("<BBH", blob[node:node + 4])
            pos = node + 4
            if is_leaf:
                for _ in range(count):
                    name = blob[pos:pos + key_size].rstrip(b"\0").decode()
                    cid, length = struct.unpack("<II", blob[pos + key_size:
                                                            pos + key_size + 8])
                    out[name] = (cid, length)
                    pos += key_size + val_size
            else:
                children = []
                for _ in range(count):
                    child, = struct.unpack("<Q", blob[pos + key_size:
                                                      pos + key_size + 8])
                    children.append(child - base)   # file offset -> blob offset
                    pos += key_size + 8
                for child in children:
                    walk(child)

        walk(0)
        return out

    # ── the R-tree data index ───────────────────────────────────────────────
    def _overlapping_blocks(self, cid: int, start: int, end: int
                            ) -> list[tuple[int, int]]:
        """(offset, size) of every data block overlapping the query interval."""
        off = self._full_index_off
        magic, block_size, *_ = struct.unpack(
            "<IIQIIIIQII", http_range(self.url, off, off + 47))
        if magic != RTREE_MAGIC:
            raise ValueError(f"bad R-tree magic 0x{magic:08x}")

        def overlaps(s_cid, s_base, e_cid, e_base) -> bool:
            """Interval comparison on (chrom id, position) pairs, not positions.

            A node can span several chromosomes, so comparing only positions
            would silently return blocks from the wrong chromosome.
            """
            return ((s_cid < cid or (s_cid == cid and s_base < end)) and
                    (e_cid > cid or (e_cid == cid and e_base > start)))

        blocks: list[tuple[int, int]] = []
        todo = [off + 48]                       # the root node
        while todo:
            node_off = todo.pop()
            # One request per node: its header plus every record it could hold.
            # A leaf record is 32 bytes, so this is a few KB.
            node = http_range(self.url, node_off, node_off + 4 + block_size * 32 - 1)
            is_leaf, _, count = struct.unpack("<BBH", node[:4])
            size = 32 if is_leaf else 24
            for i in range(count):
                rec = node[4 + i * size: 4 + (i + 1) * size]
                if is_leaf:
                    s_cid, s_base, e_cid, e_base, d_off, d_size = struct.unpack(
                        "<IIIIQQ", rec)
                    if overlaps(s_cid, s_base, e_cid, e_base):
                        blocks.append((d_off, d_size))
                else:
                    s_cid, s_base, e_cid, e_base, child = struct.unpack("<IIIIQ", rec)
                    if overlaps(s_cid, s_base, e_cid, e_base):
                        todo.append(child)
        return blocks

    # ── values ──────────────────────────────────────────────────────────────
    def values(self, chrom: str, start: int, end: int) -> np.ndarray:
        """Per-position values over [start, end), 0-based half-open.

        Positions the file says nothing about are NaN, matching pyBigWig's
        behaviour. Callers decide what absence means; the notebook argues that
        for phyloP it is "no alignment here", not "no constraint here".
        """
        if chrom not in self.chroms():
            raise KeyError(f"{chrom} not in this bigWig "
                           f"(it has {len(self.chroms())} sequences)")
        cid, length = self.chroms()[chrom]
        if not 0 <= start < end <= length:
            raise ValueError(f"{chrom}:{start}-{end} outside 0-{length}")

        out = np.full(end - start, np.nan, dtype=np.float32)
        for d_off, d_size in self._overlapping_blocks(cid, start, end):
            raw = http_range(self.url, d_off, d_off + d_size - 1)
            if self._uncompress_buf_size:
                raw = zlib.decompress(raw)
            b_cid, b_start, b_end, step, span, sec_type, _, count = struct.unpack(
                "<IIIIIBBH", raw[:24])
            if b_cid != cid:
                continue            # a block shared with a neighbouring chrom
            self._scatter(out, raw[24:], start, end, sec_type, count,
                          b_start, step, span)
        return out

    @staticmethod
    def _scatter(out, body, start, end, sec_type, count, b_start, step, span):
        """Write one data section's intervals into the output array."""
        if sec_type == BEDGRAPH:
            rec = np.dtype([("start", "<u4"), ("end", "<u4"), ("val", "<f4")])
            items = np.frombuffer(body, dtype=rec, count=count)
            spans = zip(items["start"], items["end"], items["val"])
        elif sec_type == VARSTEP:
            rec = np.dtype([("start", "<u4"), ("val", "<f4")])
            items = np.frombuffer(body, dtype=rec, count=count)
            spans = ((s, s + span, v) for s, v in zip(items["start"], items["val"]))
        elif sec_type == FIXEDSTEP:
            vals = np.frombuffer(body, dtype="<f4", count=count)
            starts = b_start + np.arange(count, dtype=np.int64) * step
            spans = ((s, s + span, v) for s, v in zip(starts, vals))
        else:
            raise ValueError(f"unknown bigWig section type {sec_type}")

        for s, e, v in spans:
            lo, hi = max(int(s), start), min(int(e), end)
            if hi > lo:
                out[lo - start:hi - start] = v
