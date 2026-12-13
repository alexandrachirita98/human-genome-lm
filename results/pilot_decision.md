# Pilot result and main-run size

Measured on ucsx-ncit-gpu-wn100, NVIDIA A100-PCIE-40GB, torch 2.5.1+cu121,
driver 615.71.09, 2026-12-11. Job 324303, three-way array, one hour each.
(Job 324297 was the earlier attempt; it died on a missing data/corpus before
any training step and produced no numbers.)

| layers | hidden | window | batch | params | steps/s | M letters/s | passes/24h | steps in 1h | val_loss |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| 6 | 384 | 1024 | 64 | 11.4M | 5.54 | 0.36 | 10.16 | 18,818 | 1.2416 |
| 10 | 512 | 1024 | 32 | 32.5M | 5.62 | 0.18 | 5.15 | 19,210 | 1.2504 |
| 12 | 768 | 2048 | 12 | 86.5M | 2.80 | 0.07 | 1.92 | 10,023 | 1.2717 |

Every row reproduces from `steps/s x batch x window`, so the table is
self-consistent. `throughput.py` discards the first half of each log, so these
are warm-cache numbers.

**Chosen: 10 layers, hidden 512, window 1024, batch 32 (32.5M params).**

Reasoning: the largest configuration clearing 5 genome passes in 24 h (5.15).
The 86M config sees the genome 1.9 times, not enough for a masked LM to
converge. The 11M config clears 10.2 passes but is smaller than the
Caduceus-scale peers this work compares against.

## The hardware is slower than the plan assumed

The planning document predicted 8.14 steps/s and 7.47 passes for the chosen
config, against an A100-SXM4-40GB. This node is an A100-PCIE-40GB: lower memory
bandwidth and lower sustained clocks. Measured throughput is 0.69x the
prediction. The config does not change, but the margin is 5.15 passes against a
floor of 5.0, not 7.47, so the 24 h budget cannot be shortened.

## WARNING: throughput does not fall with model size between the two smaller configs

L6 (11.4M) and L10 (32.5M) run at the same speed: 5.54 vs 5.62 steps/s. L6 is
2.8x smaller and processes 2x more tokens per step, yet each step takes the same
~180 ms. So a fixed per-step cost of roughly 165 ms dominates at both sizes, and
GPU model math is a minority of step time. Only L12 is slow enough for compute
to bind (357 ms/step).

Consequences:

1. **The size axis is not a clean throughput curve.** Between 11M and 32M,
   parameters are nearly free; the cost is paid per step regardless.
2. **L10 costs half the data budget for no wall-clock saving** (5.15 passes vs
   10.16). The 5-pass rule still selects it, and the peer-comparison argument
   above still holds, but this is a real trade and it was not visible when the
   rule was written.
3. **GPU utilisation of 89-95% does not mean compute-bound.** It means the GPU
   is busy; here much of that is a fixed per-step cost, not useful model math.
   Two candidates, not yet separated by measurement: the `loss.item()` sync in
   `Trainer.train_step` (a host sync every step) and `Genome.sample`, which is a
   Python loop over n windows doing two bigWig interval reads each.

If that fixed cost turns out to be reducible, the whole size axis shifts and
this decision is worth revisiting before the main run.

## Measured, not assumed

- 5.62 steps/s, 0.18 M letters/s, 5.15 genome passes in 24 h
- 89-95% GPU utilisation (nvidia-smi polled during training, backgrounded so it
  overlaps the run)
- 8.5 GB of 40.96 GB memory used
- Letters/s is flat at ~186k across batch 32, 64, 96 and 128, so batch 32 is not
  a memory limit and raising it buys nothing
- `Genome.sample(32)` takes 12-13 ms standalone, ~7% of a step
- The paper budget assumed 30% utilisation; the measurement replaces it

**Cold-cache caveat.** A first probe read 2.11 steps/s climbing to 4.37; an
identical probe straight after read a flat 5.58. The bigWigs (10.7 GiB +
4.7 GiB) warm into page cache between runs. Never quote a first run.

## Phase E step budget

At 5.62 steps/s, a 2.5-hour run is **~50,600 steps** (the planning document's
8.14 steps/s predicted 73,000). Every delta-step run in phase E is bounded by
`--max-hours 2.5`, so arms are compute-matched by wall clock and step counts land
where throughput puts them. Quote the measured number wherever a step count
appears.

## Not used as a size ranking

The pilot ran with `--steps 100000000 --max-hours 1.0`, so all three configs sat
in warmup plus the flat top of the cosine for their entire hour. Their final
losses are not a size comparison. Phase E does that, with real step counts.


## Addendum: the LR never decayed in any pilot arm

Checked against `pretrain.py:112`. At the step each arm stopped on, cosine
progress was 0.017%, 0.017% and 0.008% of the decay, so the LR multiplier never
left 0.99999993. Every arm trained at constant peak LR, visible directly in the
`lr` column of `metrics.jsonl` (pinned at 9.9999993e-05 for thousands of steps).

So the val_loss column ranks nothing. It is recorded as evidence, and its
ordering supports the overhead finding rather than the size axis: L6, the
smallest model, finished at the LOWEST val_loss (1.2416 against L10's 1.2504),
because the fixed per-step cost let it process twice the tokens per step at the
same wall clock. A data-budget effect, not a capacity effect, and it should
reverse once the LR anneals and the larger model has enough passes to use its
parameters.

WARNING: phase E must NOT repeat the unreachable --steps. `jobs/experiment.sh`
therefore computes a reachable `--steps` from the measured 5.62 steps/s
(2.5h = 50,580 steps) and keeps `--max-hours` only as the clean-pause net.
`pretrain.py` now prints a WARNING when `--steps` is unreachable inside
`--max-hours`, so this cannot pass unnoticed again.

## 13 December A100 profiling and the 4 kb run

Flash Attention profiling reached 8.35 steps/s at 1,024 letters (batch 32,
conservation on) and 5.65 steps/s at 4,096 letters (batch 8, conservation off).
Both configurations process 32,768 letters per step. These are short profiler
measurements from job 326666, with the earlier profile from job 326569 kept
alongside it.

The context-4kb production run kept the original 50,580-step target for
comparison with the other arms. It reached that target in 2:31:27 of Slurm
wall time using a 3-hour trainer limit. It scored 0.491 AUROC and 0.104 AUPRC
with the standard 1,024-letter evaluation window.

Sources: [Flash Attention profile](profile_a100_326666_flash.log),
[earlier profile](profile_a100_326569.log), [training config](experiment/context-4kb/config.json),
and [zero-shot metrics](zeroshot/context-4kb.json).
