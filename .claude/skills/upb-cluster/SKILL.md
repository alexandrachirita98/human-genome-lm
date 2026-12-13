---
name: upb-cluster
description: Run coursework compute on the UPB fep Slurm cluster (CPU or GPU). Use when a task needs more CPU, RAM, GPU or wall time than the local machine, or the user mentions fep, the UPB cluster, Slurm, sbatch or GPUs for coursework.
---

Run work on the **UPB institutional grid**: SSH to the login node `fep` and submit Slurm jobs to compute nodes. fep is a **gateway**: it edits, syncs and submits; compute happens inside `srun`/`sbatch`.

Hardware, limits, storage, software, containers, project dirs and OpenStack: [REFERENCE.md](REFERENCE.md). Connection problems: [SETUP.md](SETUP.md).

## Facts that shape every job

- The SSH alias `fep` (in `~/.ssh/config`, with a key and a ControlMaster socket) is how you reach the cluster. Run remote commands as `ssh -o BatchMode=yes fep '<cmd>'`.
- **Home quota: 50 GB for students, enforced by deleting the home directory of users over quota.** venvs, datasets, model weights, `.sif` images and the Apptainer cache (`~/.apptainer/cache`) all count. Check `du -sh ~ ~/.apptainer ~/.cache` before large downloads, and keep results small.
- Student accounts: at most **2 running jobs**, **12 h** per job, and at most **3 GPUs and 3 nodes in use at once** across all jobs. Read the live values in step 2. Always pass `-t`; partitions set no default.
- Memory is allocated per core. For more RAM ask for more cores (`-c`) or raise `--mem-per-cpu` up to the partition's `MaxMemPerCPU`.
- GPUs appear only with `--gres=gpu:N` (or `gpu:<model>:N`), even on a GPU partition.
- Several partitions belong to research-project accounts. Access is decided by `AllowAccounts`/`DenyAccounts`; `sbatch --test-only` ignores it, so only a real job proves access.
- Software comes from the user: a venv (or Miniforge) under `$HOME` for Python, Apptainer images for CUDA, Java or anything else. Compute nodes have internet access, so `pip install` and `apptainer pull` work inside jobs. There is no Docker, conda, CUDA toolkit or MPI module. `apptainer run` is blocked on fep; run containers inside jobs.
- `$HOME` is shared with every compute node; there is no `/scratch`. Each node has a local `/tmp` for job-local temp files.

## Steps

1. **Check the link.** `ssh -o BatchMode=yes -o ConnectTimeout=15 fep hostname`. Done when it prints a `fep*.grid.pub.ro` host. If it fails, follow [SETUP.md](SETUP.md): diagnose the cause, then give the user the fix commands. A browser/OTP login at login.upb.ro means the user runs `ssh fep` in their terminal, then you retry. Their credentials and the login step stay with the user.
2. **Read the live state.** One call:
   ```bash
   ssh -o BatchMode=yes fep 'sacctmgr -nP show assoc user=$USER format=account,qos,maxwall,grptres;
     sacctmgr -nP show qos format=name,maxjobspu;
     sinfo -o "%P %a %D %t %c %m %G";
     scontrol show partition | grep -E "PartitionName|Accounts|MaxMemPerCPU";
     squeue -h -o "%P %T" | sort | uniq -c;
     du -sh ~ 2>/dev/null'
   ```
   Done when you know the account, job cap, walltime cap, GPU/node cap, which partitions accept the account, which are up, how deep each queue is, and how much quota is left.
3. **Pick the partition.** CPU → `haswell`. GPU → `ucsx` (A100 40 GB, usually a short queue); `dgxa100`/`dgxh100` only when the job needs their bigger nodes, since they queue much longer and the 3-GPU cap still applies. Done when you can state partition, cores, memory, GPUs and a `-t` under the walltime cap.
4. **Sync the code.** `rsync -az --exclude .git --exclude .venv ./ fep:~/hw/<project>/`. Keep datasets on fep and transfer them once; download big public data directly on the cluster inside a job.
5. **Build the environment once**, inside a job so it runs on a node:
   `ssh fep 'cd ~/hw/<project> && srun -p haswell -t 00:30:00 -c 4 bash -c "python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"'`
   GPU Python packages bring their own CUDA runtime (for example PyTorch wheels); the node driver supports current CUDA versions.
6. **Smoke test** with `srun` on the chosen partition, a 5-minute limit and the smallest input. Done when the job exits 0 and prints expected output.
7. **Submit the real run** with an `sbatch` script in the project (template below). Done when `sbatch` prints a job ID.
8. **Monitor** with `squeue -u $USER` and `sacct -j <id> -o JobID,State,Elapsed,MaxRSS,ExitCode`; read `slurm-<id>.out`. Done when the job is `COMPLETED` with exit code `0:0`; on `FAILED`/`OUT_OF_MEMORY`/`TIMEOUT`, read the log, adjust and resubmit.
9. **Fetch results** with `rsync -az fep:~/hw/<project>/results/ ./results/`. Then report partition, runtime, where outputs landed, and home usage if it grew.

## sbatch template

```bash
#!/bin/bash
#SBATCH -J hw
#SBATCH -p ucsx              # haswell for CPU-only
#SBATCH --gres=gpu:1         # drop for CPU-only; <= 3 GPUs per user
#SBATCH -c 8
#SBATCH --mem-per-cpu=4000   # <= partition MaxMemPerCPU
#SBATCH -t 04:00:00          # <= account walltime cap
#SBATCH -o slurm-%j.out
set -euo pipefail
cd ~/hw/<project>
source .venv/bin/activate
python train.py
```

Many small independent runs: use a job array (`#SBATCH --array=0-99%2`, index in `$SLURM_ARRAY_TASK_ID`); the `%2` keeps it inside the 2-running-jobs cap.
