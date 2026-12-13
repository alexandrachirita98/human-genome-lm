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

### Caduceus metrics (test chr22, from the archived JSON)

All consequences, per seed, with bootstrap 95% CIs:

| Seed | AUROC (95% CI) | AUPRC (95% CI) |
| --- | --- | --- |
| 1 | 0.5862 (0.5755-0.5959) | 0.1341 (0.1282-0.1411) |
| 2 | 0.5854 (0.5748-0.5952) | 0.1335 (0.1275-0.1405) |
| 3 | 0.5855 (0.5748-0.5952) | 0.1334 (0.1274-0.1403) |

By consequence. Compare each AUPRC with its `pos_rate`, the AUPRC of a random
score:

| Consequence | n | Pathogenic | pos_rate | AUROC seeds 1 / 2 / 3 | AUPRC seeds 1 / 2 / 3 |
| --- | ---: | ---: | ---: | --- | --- |
| all | 32,101 | 3,328 | 0.1037 | 0.586 / 0.585 / 0.585 | 0.1341 / 0.1335 / 0.1334 |
| missense | 5,373 | 2,354 | 0.4381 | 0.608 / 0.608 / 0.610 | 0.5444 / 0.5434 / 0.5450 |
| splice | 7,777 | 914 | 0.1175 | 0.615 / 0.613 / 0.614 | 0.1691 / 0.1678 / 0.1681 |
| intronic | 3,274 | 39 | 0.0119 | 0.480 / 0.480 / 0.476 | 0.0136 / 0.0135 / 0.0134 |
| nonsense | 503 | 2 | 0.0040 | 0.568 / 0.570 / 0.572 | 0.0067 / 0.0067 / 0.0068 |
| other | 15,174 | 19 | 0.0013 | 0.438 / 0.444 / 0.432 | 0.0011 / 0.0011 / 0.0011 |

The seeds agree to within 0.002 AUROC on every stratum with more than a few
dozen pathogenic variants. The intronic, nonsense and other strata hold 39, 2
and 19 pathogenic variants, too few for their AUROC to mean much.

## Random-initialization arm

`jobs/finetune_random.sh`: the main run's untrained 10 x 512 body (32.5M
parameters, 2,048-row position table, as `pretrain.py` builds it at a 1,024-base
window). Each seed draws its own body and is pooled through the same frozen
embedding path as Caduceus. `tests/test_finetune.py` checks that a random seed
equals the frozen protocol run on a checkpoint of that seed's untrained body.
Results: `random_frozen_frac100_split.json` once all three seeds finish.
