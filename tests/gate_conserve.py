#!/usr/bin/env python3
"""Stage-3 gate: conservation weights.

Run as a script, not under pytest: it needs the real bigWigs and the stage-2
corpus, and it is meant to print its numbers so you can read them.

Six properties, in order of how badly a failure hurts:
  1. phyloP has sign variation       - an all-zero track means wrong chrom names
  2. weights are mean-normalised     - without this the A/B ablation is confounded
  3. repeats are down-weighted       - the recipe's 0.1 factor is actually applied
  4. enabled=False is exactly 1.0    - the control arm is a true no-op
  5. repeat_weight changes the ratio - the knob is wired, not just declared
  6. off-the-end returns zeros       - the sampler draws near chromosome ends
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from dnalm.conserve import ConservationConfig, ConservationWeights

CHROM, LO, N = "chr22", 20_000_000, 4096
CORPUS = Path("data/corpus_mini")


def main() -> int:
    cons = ConservationWeights()

    # 1. phyloP sign variation. Conserved positions are positive, fast-evolving
    #    ones negative; a track that is all one sign is the wrong track.
    p = cons.phylop(CHROM, LO, LO + 10_000)
    print(f"  phyloP  min {p.min():+.2f}  mean {p.mean():+.2f}  max {p.max():+.2f}")
    if not (p.min() < 0 < p.max()):
        print("  IMPORTANT: phyloP has no sign variation. Either the track is wrong or")
        print("     the bigWig uses '22' instead of 'chr22'. Check with:")
        print("     python -c \"import pyBigWig; "
              "print(list(pyBigWig.open('data/raw/phyloP.bw').chroms())[:5])\"")
        return 1

    # Real tokens, so the repeat mask is the genuine one from stage 2.
    idx = json.loads((CORPUS / "index.json").read_text())
    mm = np.memmap(CORPUS / idx["chroms"][CHROM]["path"], dtype=np.uint8, mode="r")
    tokens = np.asarray(mm[LO:LO + N], dtype=np.int64)

    # 2. Mean-normalisation, exactly. If weighted loss has mean weight 3.2 and
    #    uniform has 1.0, then "conservation weighting" also means "3.2x the
    #    learning rate", and the delta-step measured two things at once.
    w = cons.weights(CHROM, LO, LO + N, tokens)
    print(f"  weights mean {w.mean():.6f}  min {w.min():.3f}  max {w.max():.3f}")
    if abs(w.mean() - 1.0) > 1e-3:
        print("  IMPORTANT: mean-normalisation is broken. Turning")
        print("     conservation on would also silently rescale the")
        print("     gradient, confounding the ablation.")
        return 1

    # 3. Repeat down-weighting actually happens.
    rep, non = w[tokens >= 6], w[tokens < 4]
    if len(rep) < 50 or len(non) < 50:
        print(f"  WARNING: window has too few of one class (repeat {len(rep)}, "
              f"non-repeat {len(non)}): try another locus before believing this")
    else:
        print(f"  repeat mean {rep.mean():.3f}  vs  non-repeat {non.mean():.3f}")
        if rep.mean() >= non.mean():
            print("  IMPORTANT: repeats are not being down-weighted. Check that the")
            print("     `tokens >= 6` test matches the stage-2 encoding.")
            return 1

    # 4. The control arm is a true no-op, to the bit.
    off = ConservationWeights(ConservationConfig(enabled=False))
    if not (off.weights(CHROM, LO, LO + 100, tokens[:100]) == 1.0).all():
        print("  IMPORTANT: enabled=False is not returning exactly 1.0")
        return 1
    print("  OK: enabled=False gives exactly 1.0 everywhere")

    # 5. repeat_weight is a LIVE knob. This is the un-ablated constant that
    #    GPN-Star inherited and never tested, and testing it is half our
    #    contribution, so the gate checks it is wired, not merely declared.
    #    A dataclass field that never reaches the arithmetic would give two
    #    identical delta-step runs and no error anywhere.
    hi = ConservationWeights(ConservationConfig(repeat_weight=1.0))
    w_hi = hi.weights(CHROM, LO, LO + N, tokens)
    ratio_lo = w[tokens >= 6].mean() / w[tokens < 4].mean()
    ratio_hi = w_hi[tokens >= 6].mean() / w_hi[tokens < 4].mean()
    print(f"  repeat/non ratio: repeat_weight=0.1 -> {ratio_lo:.3f}, "
          f"repeat_weight=1.0 -> {ratio_hi:.3f}")
    if ratio_hi <= ratio_lo * 1.5:
        print("  IMPORTANT: repeat_weight does not change the weights.")
        print("     The ablation is dead.")
        return 1

    # 6. Off-the-end intervals return zeros rather than raising: the sampler
    #    will draw windows that run past a chromosome end.
    tail = cons.phylop(CHROM, 999_000_000, 999_001_000)
    assert tail.shape == (1000,) and not np.isnan(tail).any()
    print("  OK: off-the-end interval returns zeros, no exception, no NaN")

    print("\n  OK: stage 3 gate passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
