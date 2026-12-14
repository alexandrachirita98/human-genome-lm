# human-genome-lm

A small DNA language model pretrained on the human reference genome (hg38),
used to predict whether a single-letter DNA variant is pathogenic.

The model is a masked language model over DNA letters. A variant is scored
zero-shot by how much less likely the model finds the alternate letter than the
reference letter at that position. Scores are evaluated on ClinVar variants
from held-out chromosomes and compared against phyloP conservation, the
standard baseline. A second stage fine-tunes a classifier head on top of the
pretrained body, with the same head on public checkpoints (Caduceus,
Nucleotide Transformer v2) for comparison.

## Approach

- **Corpus:** hg38 with soft-masked repeats kept, encoded as uint8 tokens.
  Train on chr1-20, X and Y; validate on chr21; test on chr22.
- **Pretraining:** masked language modelling with a per-position loss weight
  derived from phyloP and phastCons (470-way), following the GPN-Star recipe.
  Repeats are down-weighted by a configurable factor.
- **Main config:** 10 layers, hidden size 512, window 1024, 32.5M parameters,
  chosen from a measured pilot on an A100 (`results/pilot_decision.md`).
- **Zero-shot scoring:** log-likelihood ratio of alternate vs reference letter.
  Metrics are AUROC and AUPRC with bootstrap 95% confidence intervals, overall
  and per variant consequence.
- **Experiments:** six arms at roughly 2.5 A100 GPU-hours each,
  each changing one setting relative to its comparison arm. Arms, hypotheses
  and predictions are defined in `dnalm/experiments.py`.

## Results (2.5 h runs)

Test split: 32,101 ClinVar variants, 10.4% pathogenic (random AUPRC is 0.104).

| Arm | Change | Val loss | AUROC | AUPRC (95% CI) |
| --- | --- | --- | --- | --- |
| baseline | uniform sampling, no conservation weights | 1.133 | 0.516 | 0.111 (0.106-0.117) |
| conservation | + conservation loss weights | 1.198 | 0.526 | 0.111 (0.106-0.116) |
| repeat-ablation | conservation, repeat weight 1.0 | 1.180 | 0.513 | 0.106 (0.101-0.111) |
| conserved-windows | sample from conserved windows | 1.249 | 0.483 | 0.102 (0.097-0.107) |
| no-rc | baseline without reverse-complement augmentation | 1.122 | 0.517 | 0.108 (0.104-0.114) |
| context-4kb | 4,096-letter pretraining windows, 1,024-letter scoring windows | 1.210¹ | 0.491 | 0.104 (0.100–0.110) |
| phyloP | conservation score, no model | - | 0.918 | 0.655 (0.636-0.674) |

¹ Re-scored from the final checkpoint on 1,024-letter validation windows like the other arms (`scripts/revalidate.py`, `results/revalidate_1024.json`); the training log, which validated on 4,096-letter windows, reads 1.216.

After about half a pass over hg38, all six arms beat random letter guessing.
Their overall zero-shot AUPRC intervals overlap the pathogenic prevalence
of 0.104. The conservation arm had the highest overall AUROC (0.526).
The baseline arm reached 0.630 AUROC on missense variants.

### Public checkpoints on the same chr22 test set

| Model | Evaluation | AUROC | AUPRC |
| --- | --- | --- | --- |
| Caduceus-ph | Zero-shot | 0.539 | 0.131 (95% CI 0.123–0.140) |
| NTv2 50M | Zero-shot | 0.470 | 0.096 (95% CI 0.092–0.101) |
| Caduceus-ph | Frozen backbone, trained head | 0.5857 ± 0.0004 | 0.1337 ± 0.0004 |
| NTv2 50M | Frozen backbone, trained head | 0.7607 ± 0.0009 | 0.3969 ± 0.0013 |
| Untrained 32.5M body (random weights) | Frozen backbone, trained head | 0.5572 ± 0.0015 | 0.1334 ± 0.0023 |

Frozen-head figures are mean ± sample standard deviation over three seeds, each trained for five epochs with all training labels. Per-seed ClinVar metrics: [Caduceus](results/finetune/caduceus_frozen_frac100_split.json), [NTv2](results/finetune/ntv2_frozen_frac100_split.json), [random weights](results/finetune/random_frozen_frac100_split.json).

The zero-shot comparisons and the frozen-head runs use the same held-out
chr22 set. The supervised runs train a head on ClinVar labels. NTv2 scores
worst zero-shot but best with a trained head: its embeddings carry signal that
its masked-token probabilities do not. Caduceus with a head barely beats random
weights on AUPRC. phyloP remains the strongest overall score (AUROC 0.918,
AUPRC 0.655).

Full results are in [the six-arm summary](results/experiments.json),
[the consequence breakdown](results/experiments_by_stratum.json),
and [public zero-shot scores](results/zeroshot/).

## Quick start

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt -e '.[train,dev]'
source .venv/bin/activate

python -m pytest -q          # unit tests
./run.sh gates               # stage gates, ~2 min on CPU
```

Every stage runs through `./run.sh <command>`: `corpus`, `conserved-index`,
`variants`, `gates`, `pretrain`, `zeroshot`, `finetune`. Full data downloads,
cluster (SLURM) jobs and troubleshooting are in [RUNBOOK.md](RUNBOOK.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `dnalm/` | Package: genome sampler, model, pretraining, evaluation, fine-tuning, encoder wrappers |
| `scripts/` | Data download and build, scoring, plots, throughput and profiling |
| `jobs/` | SLURM job scripts |
| `tests/` | Unit tests and the eight stage gates |
| `notebooks/` | One analysis notebook per dataset ([guide](notebooks/README.md)) |
| `results/` | Experiment results, pilot decision, plots |

## Data sources

- hg38 soft-masked genome, phyloP and phastCons 470-way:
  [UCSC](https://hgdownload.soe.ucsc.edu/goldenPath/hg38)
- Variant labels: [ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/)
  (GRCh38, review status of at least one star)

Data files are not stored in the repository; the scripts in `scripts/`
download and build them.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).
