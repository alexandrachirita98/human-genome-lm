# Primary three-way ClinVar comparison (final main-run encoder)

Ticket 07. Frozen-head arms on the chromosome split, plus the zero-shot and
phyloP references. Test set is ClinVar chr22: 32,101 scored variants,
3,328 pathogenic, prevalence 0.1037 (the AUPRC of a random score).

## What produced this

| Item | Value |
| --- | --- |
| Encoder checkpoint | `runs/main/ckpt_final.pt`, sha256 `5065386f0efbc391…` |
| Main run | 800,000 steps, 27.82 GPU-hours, val loss 0.9713 (chr21), jobs 327176 / 327534 / 328190 (11 h 45 + 11 h 46 + 4 h 20) |
| Frozen-head job | 328191 (`jobs/finetune_main.sh`, COMPLETED, 2 h 36 min, A100 40 GB) |
| Zero-shot job | 328198 (`scripts/score_runs.py runs/main`, COMPLETED, 9 min) |
| Variant table | `data/variants/clinvar.parquet`, `data_version` `f56977139269579f` |
| Control arms | `random`, `caduceus`, `ntv2` from `results/finetune/*_frozen_frac100_split.json` |

Every arm shares the same head settings, split column, label fraction and
seeds; `train_settings` is byte-identical across the three arms that record
it, and the Caduceus evidence is in
[`chromosome_split_inputs.md`](chromosome_split_inputs.md).

## Headline: all consequences

Mean over seeds 1, 2 and 3, with the standard deviation across seeds and the
bootstrap 95% CI of seed 1.

| Arm | AUROC | AUPRC | AUPRC 95% CI (seed 1) | vs prevalence |
| --- | ---: | ---: | --- | ---: |
| Ours (`dnalm`, main run) | 0.679 ± 0.0012 | **0.2213** ± 0.0002 | 0.208–0.234 | 2.13× |
| Random weights | 0.557 ± 0.0012 | **0.1334** ± 0.0019 | 0.129–0.144 | 1.29× |
| Caduceus | 0.586 ± 0.0003 | **0.1337** ± 0.0003 | 0.128–0.141 | 1.29× |
| NTv2 50M | 0.761 ± 0.0007 | **0.3969** ± 0.0010 | 0.379–0.414 | 3.83× |
| Zero-shot, same checkpoint | 0.583 | 0.1362 | 0.130–0.143 | 1.31× |
| phyloP (reference) | 0.918 | 0.6545 | 0.636–0.674 | 6.31× |

## By consequence (mean AUPRC over seeds)

Compare each cell with `pos_rate`, the AUPRC a random score would reach.

| Consequence | n | Pathogenic | pos_rate | Ours | Random | Caduceus | NTv2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 32,101 | 3,328 | 0.1037 | 0.2213 | 0.1334 | 0.1337 | 0.3969 |
| missense | 5,373 | 2,354 | 0.4381 | 0.6107 | 0.4789 | 0.5442 | 0.7100 |
| splice | 7,777 | 914 | 0.1175 | 0.3569 | 0.1704 | 0.1683 | 0.3441 |
| intronic | 3,274 | 39 | 0.0119 | 0.0222 | 0.0225 | 0.0135 | 0.0300 |
| nonsense | 503 | 2 | 0.0040 | 0.0445 | 0.0066 | 0.0067 | 0.0357 |
| other | 15,174 | 19 | 0.0013 | 0.0021 | 0.0020 | 0.0011 | 0.0072 |

## Per-seed AUPRC, all consequences

| Arm | seed 1 | seed 2 | seed 3 |
| --- | ---: | ---: | ---: |
| Ours (`dnalm`, main run) | 0.2211 | 0.2212 | 0.2216 |
| Random weights | 0.1359 | 0.1314 | 0.1328 |
| Caduceus | 0.1341 | 0.1335 | 0.1334 |
| NTv2 50M | 0.3964 | 0.3960 | 0.3983 |

## Reading

- **Pretraining helps.** Our frozen body reaches AUPRC 0.221 against 0.133
  for the same architecture with random weights; the seed-1 CIs
  (0.208–0.234 and 0.129–0.144) do not overlap. The gain is not the head.
- **We beat Caduceus on this protocol.** 0.221 against 0.134, non-overlapping
  CIs, despite Caduceus being the larger public model. Caduceus barely
  separates from random weights here.
- **NTv2 50M is still ahead overall** (0.397), as expected from a model
  trained on far more data and compute. Our arm closes most of that gap on
  splice, the one stratum where the signal is local and the positives are
  plentiful: 0.357 against 0.344, with 914 positives. NTv2's overall lead
  comes mainly from missense (0.710 vs 0.611). The nonsense stratum holds
  2 positives, so no arm's value there means anything.
- **The head is worth 1.6× over zero-shot** on the same weights: 0.221
  supervised against 0.136 zero-shot.
- **phyloP still wins** (0.655). No arm in this comparison beats the
  conservation baseline, which is the honest headline for the report.
- **Intronic and `other` stay at chance** for every arm. With 39 and 19
  positives these strata carry no usable signal at this scale.

