# Recovery drill (ticket 05)

Date: 2026-12-13 (UTC). Code: branch `feat/training-recovery` plus the
backup change that copies a clean pause without `--force` (commit 6db7c54).
Every job ran `jobs/recovery_drill.sh` on `dgxa100` (one A100) from a fresh
clone on the cluster whose `data/` links to the shared corpus. The drill
config (`jobs/recovery_drill.json`) is a 0.33M-parameter smoke-size model on
the real hg38 corpus, without conservation weights, `steps` 20,000, with a
checkpoint every minute. It reached 120-140 steps/s. Checkpoints were 4 MB.

All three requirements of the ticket were met. Two parts were exercised by
stand-ins, listed under [Limits](#limits).

## (a) Graceful pause, then a replacement job

| Job | Command | Result |
| --- | --- | --- |
| 327101 | fresh `runs/drill-pause` | periodic checkpoint at step 3,645; `scancel --batch --signal=TERM` at 1 min 25 s; `[signal] received — checkpointing and stopping`; `outcome: paused`, step **5,187**, 0.020 h |
| 327102 | `--resume --max-hours 0.03` | `✓ resumed from runs/drill-pause/ckpt_last.pt at step 5187 (0.02h elapsed)`; periodic checkpoint at 12,563; `[walltime] budget reached, stopping cleanly`; `outcome: paused`, step **18,558**, 0.050 h |

Job 327102 had trained 0.020 h before it started and was given 0.03 h of its
own. It trained a further 0.030 h, so the allocation clock was not charged with
the earlier job's time. `run.json` kept one `run_id` across both jobs, with
`status: paused` after each one. Both jobs exited `0:0`.

## (b) Abrupt stop after a periodic checkpoint

| Job | Command | Result |
| --- | --- | --- |
| 327105 | fresh `runs/drill-kill` | periodic checkpoint at step **8,112**; `scancel --full --signal=KILL` 18 s later, with metrics logged to step 9,600; state `CANCELLED`; `run.json` still `running`, no pause checkpoint |
| 327106 | `--resume --max-hours 0.02` | `✓ resumed from runs/drill-kill/ckpt_last.pt at step 8112 (0.02h elapsed)`; `[resume] dropped 8 metrics records past step 8112`; periodic checkpoint at 15,450; `outcome: paused`, step **16,919** |

After the resume, `metrics.jsonl` had 84 training-loss records, one per
logged step, in increasing order. The steps from 8,200 to 9,600 from the killed
job were replaced by the resumed trajectory.

**Interrupted save.** The kill did not land during a save. A save of a 4 MB
checkpoint takes milliseconds. To exercise the case, a truncated
`ckpt_last.pt.tmp` (2.0 MB of the 4.0 MB checkpoint) was written into the run
directory before job 327106. This is what a kill between staging and renaming
leaves behind. The published `ckpt_last.pt` (sha256 `747524d1…`) loaded at step
8,112. The leftover was ignored and overwritten by the next save.

## (c) Workstation copy, failed transfer, rotation, restore

The workstation pulled the copies over ssh with `./run.sh backup push --run
<cluster-alias>:<repo-on-cluster>/runs/drill-pause` into a gitignored
directory under the main checkout's `data/`.

| Time (UTC) | Run state | `push` result |
| --- | --- | --- |
| 22:46:54 | 327101 running, periodic checkpoint 3,645 | published `step_00003645` (first copy) |
| 22:47:07 | 327101 paused at 5,187 | published `step_00005187` **without `--force`**: the checkpoint's `paused` status made it due after 0.0035 h of training |
| ~22:48 | 327102 running, periodic checkpoint 12,563 | **failed**: `sha256 mismatch … the copy is incomplete`, exit 1, `recovery point unchanged: step 5187`. No staging directory was left. |
| 22:49:25 | 327102 paused at 18,558 | published `step_00018558`; `step_00003645` was rotated out |

`backup status` then listed `step_00018558` and `step_00005187`. The failed
transfer used a fault-injection `rsync` on `PATH`, which ran the real transfer
and then truncated the received file to half its size.

**Restore into a clean run directory.** The workstation backup directory was
copied to the cluster. The original `runs/drill-pause` was moved out of
`runs/`, so no file from it was reachable. Then:

| Job | Command | Result |
| --- | --- | --- |
| 327104 | `RESTORE_FROM=<copy dir> sbatch jobs/recovery_drill.sh runs/drill-restored --resume` | `restored step 18558 into runs/drill-restored` (corpus `index.json` checked against the copy); `✓ resumed … at step 18558 (0.05h elapsed)`; trained to **20,000**, `outcome: complete`, `final_checkpoint: ckpt_final.pt`, same `run_id` as the original run |

## Last verified workstation recovery point

Step **18,558** of the drill run, 0.050 training hours, copied
2026-12-13T22:49:25Z, sha256 `c04d69b4…`. The two kept copies (8 MB) remain
under `data/backups/drill/` in the workstation checkout. The drill run
directories on the cluster were deleted after this record. The main run has
no workstation copy yet: its first `push` creates one.

## Limits

- The pause in 327101 was a `SIGTERM` sent with `scancel --batch`. This is the
  same signal and the same target as `#SBATCH --signal=B:TERM@N`. The run
  reached 120 steps/s, so it would have finished its 20,000 steps before the
  timed walltime signal. The walltime timer itself was not observed.
  Job 327102 exercised the other pause path, `--max-hours`.
- The interrupted save and the broken transfer were injected as described
  above. They were not caught live.
- The drill model is smoke-size. The main run's checkpoints are about 100
  times larger, so its saves and transfers take longer.

## Manual handoff

The procedure is in `RUNBOOK.md` under "Manual handoff between allocations".
The drill followed it:

1. Confirm the old job is in a final state in `sacct`.
2. Read `run.json`. After an abrupt stop, read the last `[ckpt]` line.
3. Run `backup push`.
4. Resubmit the same command with `--resume`.
5. Check the `resumed … at step N` line.
