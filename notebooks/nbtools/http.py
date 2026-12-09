"""Retrying HTTP helpers for the dataset-discovery notebooks.

Every network call in the notebooks goes through one of these, so a flaky
connection retries instead of failing a run halfway through. The public
services here (UCSC, NCBI, HuggingFace) are shared infrastructure, so we keep
the call count small and the timeouts generous.
"""
from __future__ import annotations

import gzip
import json
import time
import urllib.error
import urllib.request
import zlib

DEFAULT_TIMEOUT = 120
DEFAULT_RETRIES = 6
BACKOFF = 4.0
MAX_BACKOFF = 120.0

# NCBI and HuggingFace both prefer a real User-Agent; the default urllib one
# gets throttled.
UA = {"User-Agent": "aait-project/1.0 (dataset discovery notebook)"}

TRANSIENT = (urllib.error.URLError, TimeoutError, ConnectionResetError)


def retrying_urlopen(request_or_url, timeout=DEFAULT_TIMEOUT,
                     retries=DEFAULT_RETRIES, backoff=BACKOFF):
    """urlopen with exponential backoff. Returns a response you must close.

    Why exponential rather than a fixed delay: UCSC's file server throttles a
    client that makes many requests in quick succession, and a notebook that
    reads a bigWig does exactly that. When it throttles, it stops answering
    for tens of seconds, so three tries 3 seconds apart all fail and the cell
    dies on a server that is working fine.

    Waits 4s, 8s, 16s, 32s, 64s, capped at MAX_BACKOFF, which is enough to
    ride out the throttle. Be patient rather than clever here: these are free
    public services and the polite thing is to back off, not to retry harder.

    Raises the last error as a RuntimeError naming the URL, so a failed cell
    says which service gave up rather than showing a bare socket error.
    """
    if isinstance(request_or_url, str):
        request_or_url = urllib.request.Request(request_or_url, headers=UA)
    last = None
    for attempt in range(retries):
        try:
            return urllib.request.urlopen(request_or_url, timeout=timeout)
        except TRANSIENT as exc:
            # A 404 is an answer, not a flaky connection. Do not retry it.
            if isinstance(exc, urllib.error.HTTPError) and exc.code < 500:
                raise
            last = exc
            if attempt < retries - 1:
                time.sleep(min(backoff * 2 ** attempt, MAX_BACKOFF))
    raise RuntimeError(
        f"failed after {retries} attempts: {request_or_url.full_url}\n"
        f"  last error: {type(last).__name__}: {last}\n"
        f"  If this is hgdownload.soe.ucsc.edu, you are probably being "
        f"throttled for making too many requests at once. Wait a few minutes "
        f"and re-run; do not run several of these notebooks in parallel."
    ) from last


def get_json(url, timeout=DEFAULT_TIMEOUT, retries=DEFAULT_RETRIES):
    """Fetch and parse one JSON response."""
    with retrying_urlopen(url, timeout=timeout, retries=retries) as resp:
        return json.load(resp)


def head(url, timeout=60):
    """HEAD one URL. Returns (status, content_length, accept_ranges).

    `accept_ranges == "bytes"` is the property that decides whether a file has
    to be downloaded or can be read in place, which is the single most useful
    fact about a multi-gigabyte genomics file.
    """
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with retrying_urlopen(req, timeout=timeout) as resp:
        size = resp.headers.get("Content-Length")
        return (resp.status,
                int(size) if size is not None else None,
                resp.headers.get("Accept-Ranges"))


def http_range(url, start, end, timeout=DEFAULT_TIMEOUT):
    """Fetch bytes [start, end] inclusive, the way HTTP Range counts them.

    Note the inclusive end: `Range: bytes=0-63` returns 64 bytes. This is the
    one place in the project where an interval is closed on both sides, and
    mixing it up with the 0-based half-open genomic coordinates is an easy
    mistake to make.
    """
    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
    with retrying_urlopen(req, timeout=timeout) as resp:
        return resp.read()


def stream_gzip_prefix(url, max_bytes, chunk=256 * 1024, timeout=DEFAULT_TIMEOUT):
    """Decompress the first `max_bytes` of a gzipped URL, then stop.

    A plain .gz is one stream: you cannot seek into the middle of it, so a
    range request on the compressed bytes is useless. But you *can* start
    reading it and hang up early, which is how we look at a 458 MB file's
    actual rows without storing it.

    Returns the decompressed prefix as bytes. The last line is almost certainly
    truncated mid-row, so callers should drop it.
    """
    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    out = bytearray()
    with retrying_urlopen(url, timeout=timeout) as resp:
        while len(out) < max_bytes:
            block = resp.read(chunk)
            if not block:
                break
            out += decomp.decompress(block)
    return bytes(out)
