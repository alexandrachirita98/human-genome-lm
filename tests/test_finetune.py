"""Stage-8 gate, part 3: head #2 and the three head modes.

The frozen linear probe is not a throwaway baseline. In the Evo 2 paper a ridge
regression on frozen embeddings beat the 40B model's own zero-shot score; the
frozen probe is what separates "the body learned biology" from "the head
memorised the training set". If it is not actually frozen that separation is
gone, and nothing in the numbers will tell you.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from dnalm.finetune import HeadConfig, VariantClassifier, make_pairs
from dnalm.model import DnaLM, ModelConfig

TINY = ModelConfig(hidden=64, layers=4, heads=4, ffn=128, max_len=128)
CORPUS = "data/corpus_mini"


def test_frozen_means_zero_trainable_body_params():
    m = VariantClassifier(DnaLM(TINY), HeadConfig(mode="frozen"))
    assert sum(p.numel() for p in m.body.parameters() if p.requires_grad) == 0


def test_full_means_all_trainable():
    m = VariantClassifier(DnaLM(TINY), HeadConfig(mode="full"))
    tr = sum(p.numel() for p in m.body.parameters() if p.requires_grad)
    assert tr == sum(p.numel() for p in m.body.parameters())


def test_adapter_is_strictly_between():
    body = DnaLM(TINY)
    tot = sum(p.numel() for p in body.parameters())
    m = VariantClassifier(body, HeadConfig(mode="adapter"))
    tr = sum(p.numel() for p in m.body.parameters() if p.requires_grad)
    assert 0 < tr < tot, (tr, tot)


def test_frozen_body_weights_do_not_move_under_training():
    """requires_grad=False is necessary but not sufficient: an optimizer handed
    the body's parameters anyway would still move them. This runs real steps and
    checks the weights afterwards."""
    body = DnaLM(TINY)
    m = VariantClassifier(body, HeadConfig(mode="frozen"))
    before = {k: v.clone() for k, v in m.body.state_dict().items()}
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],
                            lr=1e-2)
    x = torch.randint(0, 4, (4, 128))
    for _ in range(3):
        opt.zero_grad()
        m(x, x).pow(2).mean().backward()
        opt.step()
    for k, v in m.body.state_dict().items():
        assert torch.equal(before[k], v), f"frozen body moved: {k}"


def test_head_output_is_one_logit_per_pair():
    m = VariantClassifier(DnaLM(TINY), HeadConfig(mode="frozen"))
    x = torch.randint(0, 4, (5, 128))
    assert m(x, x).shape == (5,)


def test_changing_the_alt_base_changes_the_prediction():
    """The head must actually read BOTH sequences. A head wired to look only at
    the ref vector would give the same logit for every alt allele: a
    classifier that cannot possibly work, showing up as a mediocre-but-
    plausible AUROC rather than as an error."""
    torch.manual_seed(0)
    m = VariantClassifier(DnaLM(TINY), HeadConfig(mode="frozen")).eval()
    ref = torch.randint(0, 4, (1, 128))
    alt1, alt2 = ref.clone(), ref.clone()
    alt1[0, 64] = (ref[0, 64] + 1) % 4
    alt2[0, 64] = (ref[0, 64] + 2) % 4
    with torch.no_grad():
        o1, o2 = m(ref, alt1).item(), m(ref, alt2).item()
    assert abs(o1 - o2) > 1e-6, "the alt sequence is not reaching the head"


def test_pool_window_is_narrower_than_the_sequence():
    """pool_bp=192, NOT Caduceus's 1536: a variant's effect is local, and
    pooling the whole window dilutes it."""
    cfg = HeadConfig(mode="frozen", pool_bp=16)
    m = VariantClassifier(DnaLM(TINY), cfg).eval()
    with torch.no_grad():
        pooled = m.pool_tokens(torch.randint(0, 4, (1, 128)))
    assert pooled.shape == (1, 64)
    assert cfg.pool_bp < 128, "pooling the whole sequence defeats the purpose"


@pytest.mark.skipif(not Path(CORPUS, "index.json").exists(),
                    reason="stage 2 corpus required")
def test_make_pairs_differs_in_exactly_one_position():
    """The ref/alt pair must differ at the CENTRE and nowhere else.

    This is the function where a one-base offset would build an "alt" sequence
    that differs at the variant's neighbour, giving a classifier that is being
    asked the wrong question, with no error and a plausible AUROC."""
    from dnalm.genome import Genome, GenomeConfig
    g = Genome(GenomeConfig(corpus=CORPUS, split="test", window=128))
    pos0 = 20_000_000
    base = "ACGT"[int(g.fetch("chr22", pos0, pos0 + 1)[0]) % 6]
    alt = "ACGT"[("ACGT".index(base) + 1) % 4]
    v = pd.DataFrame([{"chrom": "chr22", "pos": pos0 + 1, "ref": base,
                       "alt": alt, "label": 1}])
    ref, altx, y, keep = make_pairs(g, v, window=128)
    assert keep.tolist() == [True]
    diff = np.flatnonzero(ref[0] != altx[0])
    assert diff.tolist() == [64], diff
    assert altx[0, 64] == "ACGT".index(alt)


# ── resume by completed seed (ADR 0001) ─────────────────────────────────────
# A seed is the recovery unit: its head and its metric rows are published
# together, and a retry reuses it only when everything that shaped it matches.

import functools
import json as _json

import dnalm.finetune as ft

WIN = 64


@pytest.fixture
def fx(tmp_path: Path, monkeypatch) -> dict:
    """A tiny corpus (one train, val and test chromosome), a ClinVar-shaped
    table whose ref alleles match it, and a small DnaLM checkpoint. Bootstrap
    CIs are cut to 20 resamples: at 1000 they are 90% of the runtime here."""
    monkeypatch.setattr(ft, "evaluate", functools.partial(ft.evaluate, n_boot=20))
    rng = np.random.default_rng(0)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    chroms, seqs = {}, {}
    for c in ("chr1", "chr21", "chr22"):
        seq = rng.integers(0, 4, 4000, dtype=np.uint8)
        seq.tofile(corpus / f"{c}.u8")
        chroms[c] = {"path": f"{c}.u8", "length": len(seq)}
        seqs[c] = seq
    (corpus / "index.json").write_text(_json.dumps({"chroms": chroms}))

    rows = []
    for c, split, n in (("chr1", "train", 60), ("chr21", "val", 40), ("chr22", "test", 40)):
        for i, pos0 in enumerate(rng.choice(np.arange(100, 3900), n, replace=False)):
            ref = int(seqs[c][pos0])
            rows.append({"chrom": c, "pos": int(pos0) + 1, "ref": "ACGT"[ref],
                         "alt": "ACGT"[(ref + 1) % 4], "label": i % 2,
                         "consequence": "missense", "gene": f"{c}G{i}",
                         "split": split, "source": "clinvar", "review_stars": 2})
    variants = tmp_path / "variants.parquet"
    pd.DataFrame(rows).to_parquet(variants)

    ckpt = tmp_path / "enc.pt"
    torch.manual_seed(0)
    DnaLM(TINY).save(ckpt)
    return {"corpus": corpus, "variants": variants, "ckpt": ckpt,
            "out": tmp_path / "out", "cache": tmp_path / "cache",
            "seeds": tmp_path / "seeds"}


def _argv(fx: dict, *extra: str) -> list[str]:
    return ["--arm", "dnalm", "--checkpoint", str(fx["ckpt"]),
            "--variants", str(fx["variants"]), "--corpus", str(fx["corpus"]),
            "--cache-dir", str(fx["cache"]), "--out", str(fx["out"]),
            "--seed-store", str(fx["seeds"]),
            "--window", str(WIN), "--epochs", "1", "--batch-size", "16",
            "--seeds", "1,2,3", *extra]


def _count_training(monkeypatch) -> list[int]:
    trained: list[int] = []
    real = ft.train_arm

    def spy(body, cfg, train_pairs, val_pairs, seed, *a, **k):
        trained.append(seed)
        return real(body, cfg, train_pairs, val_pairs, seed, *a, **k)

    monkeypatch.setattr(ft, "train_arm", spy)
    return trained


def _result_rows(fx: dict) -> list[dict]:
    (p,) = fx["out"].glob("*.json")
    return _json.loads(p.read_text())


def test_retry_reuses_completed_seed_and_reruns_the_interrupted_one(fx, monkeypatch):
    """Interrupt seed 2 after its head is trained but before its metrics exist.
    The retry must keep seed 1 exactly, rerun seed 2 and finish seed 3."""
    trained = _count_training(monkeypatch)
    real_eval = ft.evaluate

    def eval_then_die(scores, df, *a, **k):
        if trained[-1] == 2:
            raise KeyboardInterrupt("walltime")
        return real_eval(scores, df, *a, **k)

    monkeypatch.setattr(ft, "evaluate", eval_then_die)
    with pytest.raises(KeyboardInterrupt):
        ft.main(_argv(fx))
    assert trained == [1, 2]
    assert not list(fx["out"].glob("*.json")), "no aggregate before all seeds finish"
    seed1 = next(fx["seeds"].glob("*/seed1"))
    seed1_rows = (seed1 / "rows.json").read_text()

    monkeypatch.setattr(ft, "evaluate", real_eval)
    trained.clear()
    ft.main(_argv(fx))
    assert trained == [2, 3], "seed 1 was complete and must not be retrained"
    assert (seed1 / "rows.json").read_text() == seed1_rows

    rows = _result_rows(fx)
    per_seed = sorted((r["seed"], r["benchmark"]) for r in rows if r["stratum"] == "all")
    assert per_seed == [(1, "clinvar_test"), (2, "clinvar_test"), (3, "clinvar_test")]
    for field in ("arm", "checkpoint", "data_version", "split_col", "seed", "train_settings"):
        assert field in rows[0], field


def test_completed_seed_keeps_a_loadable_head(fx):
    """A completed seed is usable work, not just a number: its head reloads
    into a classifier."""
    ft.main(_argv(fx, "--seeds", "1"))
    (seed_dir,) = fx["seeds"].glob("*/seed1")
    head = torch.load(seed_dir / "head.pt", weights_only=True)
    m = VariantClassifier(DnaLM(TINY), HeadConfig(mode="frozen", window=WIN))
    missing, unexpected = m.load_state_dict(head, strict=False)
    assert not unexpected and all(k.startswith("body.") for k in missing)
    assert _json.loads((seed_dir / "rows.json").read_text())


@pytest.mark.parametrize("change", ["epochs", "split", "checkpoint"])
def test_changed_run_does_not_reuse_previous_seeds(fx, monkeypatch, change):
    trained = _count_training(monkeypatch)
    ft.main(_argv(fx, "--seeds", "1"))
    assert trained == [1]

    extra: tuple[str, ...] = ("--seeds", "1")
    if change == "epochs":
        extra += ("--epochs", "2")
    elif change == "split":
        extra += ("--split-col", "gene_split")
    else:
        # Same path, new weights: what a resumed pretraining run does to
        # ckpt_last.pt. The path alone must not identify the encoder.
        torch.manual_seed(1)
        DnaLM(TINY).save(fx["ckpt"])
    trained.clear()
    ft.main(_argv(fx, *extra))
    assert trained == [1], f"changed {change} but reused the old seed"


# ── random-initialization control (ticket 04) ───────────────────────────────

def test_frozen_random_arm_is_the_frozen_protocol_on_untrained_weights(fx, tmp_path):
    """The random control must differ from the other frozen arms only in its
    weights. So seed s of the random arm equals the frozen dnalm arm run on a
    checkpoint holding seed s's untrained body: same embeddings (eval mode,
    reverse-complement averaged), same head training, same metrics."""
    from dnalm.encoders import load_encoder

    ckpt = tmp_path / "untrained_seed1.pt"
    load_encoder("random", window=WIN, seed=1).save(ckpt)

    def overall(arm: str, *extra: str) -> dict:
        out = tmp_path / f"out_{arm}"
        argv = _argv({**fx, "out": out}, "--seeds", "1", *extra)
        argv[argv.index("--arm") + 1] = arm
        ft.main(argv)
        (p,) = out.glob("*.json")
        (row,) = [r for r in _json.loads(p.read_text()) if r["stratum"] == "all"]
        return row

    trained = overall("dnalm", "--checkpoint", str(ckpt))
    rand = overall("random")
    assert rand["arm"] == "random"
    assert (rand["auroc"], rand["auprc"]) == (trained["auroc"], trained["auprc"])


def test_prefetch_producer_stops_when_consumer_fails():
    """Job 327550: a CUDA OOM in the consumer left the producer blocked on a
    full queue, and the process never exited. The worker must end with it."""
    import threading
    from dnalm.finetune import _prefetch_batches

    def endless():
        while True:
            yield (torch.zeros(2),)

    before = threading.active_count()
    with pytest.raises(RuntimeError):
        for _ in _prefetch_batches(endless(), device="cpu", queue_size=2):
            raise RuntimeError("simulated OOM")
    assert threading.active_count() == before
