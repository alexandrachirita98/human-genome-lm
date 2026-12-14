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
Results: `random_frozen_frac100_split.json`, cluster array job 327171 (tasks
1-3, one seed each, 2026-12-14, COMPLETED, about 2 h 25 min per seed). The rows
carry `data_version` `f56977139269579f` and `encoder: random-init`.

| Seed | AUROC (95% CI) | AUPRC (95% CI) |
| --- | --- | --- |
| 1 | 0.5586 (0.5476-0.5693) | 0.1359 (0.1289-0.1443) |
| 2 | 0.5573 (0.5460-0.5684) | 0.1314 (0.1249-0.1390) |
| 3 | 0.5557 (0.5442-0.5670) | 0.1328 (0.1256-0.1406) |

Mean ± SD: AUROC 0.5572 ± 0.0015, AUPRC 0.1334 ± 0.0023. AUPRC is level with
Caduceus (0.1337), so on this protocol Caduceus's frozen features add little
beyond what a head learns from an untrained body.

## NTv2 arm

`jobs/finetune_ntv2.sh`: the public NTv2 50M multi-species checkpoint
(`load_encoder("ntv2")`), frozen, same head settings as above. Cluster job
327859 (2026-12-14, COMPLETED, 1 h 59 min including embedding extraction; moved
from the full ucsx queue to dgxa100, same A100 GPU type). The rows carry
`data_version` `f56977139269579f`.

The first attempt, job 327550, ran out of GPU memory: windows near assembly
gaps tokenize letter by letter, so a padded batch reached ~800 tokens and
attention asked for 39 GiB. `NucleotideTransformerEncoder.embed_pool_center`
now splits such batches under a token budget, and `_prefetch_batches` stops its
producer thread when the consumer fails, so a crash exits instead of hanging.

| Seed | AUROC (95% CI) | AUPRC (95% CI) |
| --- | --- | --- |
| 1 | 0.7598 (0.7503-0.7683) | 0.3964 (0.3789-0.4137) |
| 2 | 0.7608 (0.7510-0.7691) | 0.3960 (0.3784-0.4132) |
| 3 | 0.7615 (0.7519-0.7701) | 0.3983 (0.3806-0.4156) |

Mean ± SD by consequence (pos_rate as in the Caduceus table):

| Consequence | AUROC | AUPRC |
| --- | --- | --- |
| all | 0.7607 ± 0.0009 | 0.3969 ± 0.0013 |
| missense | 0.7317 ± 0.0013 | 0.7100 ± 0.0023 |
| splice | 0.7378 ± 0.0011 | 0.3441 ± 0.0010 |
| intronic | 0.5876 ± 0.0083 | 0.0300 ± 0.0002 |
| nonsense | 0.6756 ± 0.0365 | 0.0357 ± 0.0115 |
| other | 0.5290 ± 0.0103 | 0.0072 ± 0.0000 |

NTv2 is the strongest frozen body here by a wide margin (AUPRC 0.397 against
0.134 for Caduceus and random weights), though still below phyloP (0.655).
Zero-shot it was the weakest (AUROC 0.470), so its embeddings carry variant
signal that its masked-token log-likelihood ratio does not.
