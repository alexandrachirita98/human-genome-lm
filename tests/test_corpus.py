"""Stage-2 gate: tokenisation. The most important tests in the repo.

No data needed: these run against the encode() lookup table directly.
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, "scripts")
from build_corpus import encode, MASK, PAD, N_TOKEN, VOCAB_SIZE  # noqa: E402


def test_uppercase_maps_to_0_3():
    assert encode(b"ACGT").tolist() == [0, 1, 2, 3]


def test_lowercase_is_preserved_as_6_9():
    """IMPORTANT: The single most important test in the repo. If this fails the repeat
    annotation is being destroyed and the repeat_weight ablation is dead."""
    assert encode(b"acgt").tolist() == [6, 7, 8, 9]


def test_repeat_mask_and_base_are_both_recoverable():
    """The whole point of the 11-token alphabet: one array carries both the base
    and the RepeatMasker annotation, with no second file to keep in sync."""
    t = encode(b"AcGt")
    assert (t >= 6).tolist() == [False, True, False, True]   # the repeat mask
    assert (t % 6).tolist() == [0, 1, 2, 3]                  # the base


def test_unknown_iupac_codes_become_n():
    assert encode(b"NRYKM").tolist() == [N_TOKEN] * 5


def test_every_byte_maps_into_vocab():
    """Fuzz the whole byte range: no input may produce an out-of-vocab id, or
    the embedding layer indexes out of bounds on some unexpected FASTA."""
    t = encode(bytes(range(256)))
    assert t.min() >= 0 and t.max() < VOCAB_SIZE


def test_encode_is_position_wise():
    """FASTA arrives in 60-char lines that get concatenated, so encode must be
    position-wise with no state carried between calls."""
    a, b = encode(b"ACGT"), encode(b"acgt")
    assert encode(b"ACGTacgt").tolist() == a.tolist() + b.tolist()


def test_mask_and_pad_are_outside_the_base_range():
    """MASK and PAD must not collide with any real base, or masking becomes
    indistinguishable from a legitimate A."""
    assert MASK not in range(4) and MASK not in range(6, 10)
    assert PAD not in range(4) and PAD not in range(6, 10)
    assert MASK != PAD
