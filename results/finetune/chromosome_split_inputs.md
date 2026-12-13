# Chromosome-split frozen-head comparison: inputs

Primary ClinVar comparison: `split` column, train chr1-20/X/Y, validation
chr21, test chr22, 100% of training labels, frozen body, seeds 1, 2, 3.

## Shared inputs

| Input | Value |
| --- | --- |
| Variant table | `data/variants/clinvar.parquet`, sha256 `f56977139269579f…` (the seed store's `data_version`) |
| Corpus index | `data/corpus/index.json`, sha256 `aef369aa9ca9a07f…` |
| Split sizes | train 1,444,397 (pos 0.122), val 18,668, test 32,102 (pos 0.104); 1 test variant dropped on ref mismatch |
| Head settings | `HeadConfig` defaults: pool 192 bp, hidden 256, dropout 0.1, LR 1e-3, weight decay 0.01, warmup 10%, 5 epochs, batch 32, window 1,024, bf16, RC-averaged embeddings; best epoch by val AUPRC |

## Caduceus arm: archived result reused

`caduceus_frozen_frac100_split.json`, cluster job 326747 (2026-12-13,
COMPLETED, 2 h 32 min), `jobs/finetune_caduceus.sh`.

The result is reused because every input that shapes it matches:

- Code: the cluster copy of `dnalm/finetune.py` and `dnalm/encoders.py` that ran
  the job is byte-identical to commit 184cc87, and was not modified after the job
  started. Since then, `HeadConfig`, `train_arm`, `predict_pairs` and the frozen
  embedding path are unchanged; later commits added only the seed store and
  cache keys.
- Data version: the cluster's only `clinvar.parquet` has the sha256 above and
  was last written before the job started. No corpus or variant file is newer
  than the job start.
- Split and labels: the rows record `split_col: split`, `label_frac: 1.0`,
  `mode: frozen`. The job log prints the split sizes above.
- Seeds: the rows hold seeds 1, 2 and 3, six strata each.
- Supervised settings: the job passed only `--mode frozen`, so it used the
  defaults listed above. The log shows 5 epochs per seed.

The archived rows predate the seed store, so they carry no `data_version` or
`train_settings` fields. This record holds that evidence instead.

## Random-initialization arm

`jobs/finetune_random.sh`: the main run's untrained 10 x 512 body (32.5M
parameters, 2,048-row position table, as `pretrain.py` builds it at a 1,024-base
window). Each seed draws its own body and is pooled through the same frozen
embedding path as Caduceus. `tests/test_finetune.py` checks that a random seed
equals the frozen protocol run on a checkpoint of that seed's untrained body.
Results: `random_frozen_frac100_split.json` once all three seeds finish.
