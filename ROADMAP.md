# Project roadmap

The first delivery is one main pretraining run of at least 24 A100 training hours and a three-way ClinVar comparison at 100% of training labels across three seeds. The repository already contains [six short runs](results/experiment/summary.md), [public zero-shot scores](results/zeroshot/), and [the chromosome-split Caduceus frozen-head result](results/finetune/caduceus_frozen_frac100_split.json). The short runs’ overall zero-shot AUPRC intervals overlap the pathogenic prevalence. Keep phyloP in the report as a reference.

## 1. Prove cluster recovery

- Reuse the pretraining checkpoint path. Keep the accumulated run clock for reporting and give each job its own walltime clock. Fix the run identity and schedule across allocations. Record pauses and completion distinctly, and ensure the metrics reflect the resumed trajectory if a run rolls back.
- Save a shared-storage checkpoint every 30 minutes and on a clean pause or completion. Copy a verified checkpoint to the workstation’s project disk every two hours and after a clean pause or completion. Keep the two newest verified workstation copies. Record the last successful copy so an offline workstation leaves a known recovery point.
- For the first main run, resubmit manually after confirming that the previous job has stopped and identifying the checkpoint step. Budget shared storage for restart copies and the snapshots needed for the evaluation curve.
- Save the trained head and metrics per seed. On retry, reuse a completed seed only when its input checkpoint, data split, and training settings match.
- Run the existing resume gate, then use short GPU jobs to exercise a graceful pause and an abrupt stop. Verify that each replacement job advances from the last saved step. Restore a workstation copy into a clean run directory with the matching configuration and data, then verify that training advances. Interrupt fine-tuning after one seed and verify that retry preserves the completed result and finishes the others.

See [the recovery decision](docs/adr/0001-training-recovery.md).

## 2. Run the core comparison

- Prepare the random-initialization frozen-head arm while recovery work proceeds. Match the main run’s encoder architecture for the random control and the Caduceus run’s supervised settings across arms. Verify the data version, seed list, and chromosome split before reusing the Caduceus result. This comparison can run before the main pretraining checkpoint is ready.
- Launch the main run after the recovery checks pass. Use the existing conservation-weighted recipe with the [pilot-selected 32.5M configuration and 1,024-base window](results/pilot_decision.md). Freeze the effective configuration before submission. Set a reachable step target from sustained A100 throughput for at least 24 training hours, and keep the target and learning-rate schedule fixed across jobs. The [cluster reference](.claude/skills/upb-cluster/REFERENCE.md) lists a typical 12-hour student job limit, so plan for sequential allocations and verify the live limit before launch.
- Track validation loss and zero-shot performance through training. Use the final checkpoint for the matching frozen-head run. Report AUROC, AUPRC, prevalence, per-seed results, and consequence breakdowns on chromosome-held-out ClinVar as the primary comparison. Before the final report, run the three arms on a gene-disjoint split, verify zero train–test gene overlap, and report that check separately.

## 3. Extend the comparison

Add the 1% and 10% label fractions, additional public checkpoints, a second matched long run, and external benchmarks after the first delivery. Select the follow-up experiment using the main-run curve and validation evidence.
