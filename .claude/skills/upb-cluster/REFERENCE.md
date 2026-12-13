# UPB fep cluster: reference

Hardware, limits and access change over time. The live commands in each section are the source of truth; the values here are the usual shape of the cluster, for planning. Facts marked **[docs]** come from the official guides at https://guides.upb.ro/docs/grid/grid-access and its sibling pages (`apptainer-usage`, `acls`, `openstack-usage`). Those pages lag behind the real hardware, so trust `sinfo`/`scontrol` when they disagree.

## Login node

- `fep.grid.pub.ro` (login nodes such as `fep8`, `fep10`): Rocky Linux, 8 cores, 16 GB RAM, shared by everyone. Edit, compile small things, sync and submit there; heavy processes get killed.
- The login banner (MOTD) carries announcements: quota policy changes and maintenance windows when batch resources are unavailable. Read it when something behaves unexpectedly.

## Partitions

Live view: `sinfo -o "%10P %30N %8c %10m %20G %10a %t %l"` and `scontrol show partition <name>`.

| Partition | Nodes | CPU | Slurm CPUs/node | RAM/node | GPUs/node | Open to students |
|---|---|---|---|---|---|---|
| `haswell` (default) | 14 | 2× Xeon E5-2640 v3 (16 cores, HT) | 32 | ~124 GB | — | yes |
| `ucsx` | 1 | 2× Xeon Gold 6326 (32 cores, HT) | 64 | ~251 GB | 3× A100 PCIe 40 GB | yes |
| `dgxa100` | 4 | DGX A100 | 256 | ~2 TB | 8× A100 | yes |
| `dgxh100` | 3 | DGX H100 | 224 | ~2 TB | 8× H100 | yes |
| `xl` | 2 | — | 56 | ~251 GB | 2× P100 | yes |
| `h200` | 7 | — | 256 | ~2.3 TB | 8× H200 | no (project account) |
| `hd` | 1 | — | 96 | ~755 GB | 10× A100 | no (project account) |
| `ml` | 2 | — | 112 | ~125 GB | 2× A100 | no (project account) |
| `sprmcrogpu` | 1 | — | 64 | ~503 GB | 8× RTX 2080 Ti | no (project account) |

- Slurm "CPUs" are hyperthreads: `-c 32` on `haswell` is the whole node (16 physical cores).
- Node features are not set and `TmpDisk` is 0, so `--constraint`/`--tmp` do nothing.
- Access is set by `AllowAccounts`/`DenyAccounts` in `scontrol show partition`. A real job on a forbidden partition gets revoked, or fails with `Invalid account or account/partition combination specified`. `sbatch --test-only` ignores access and proves nothing.
- [docs] The guide still lists `nehalem` (24-core, ~48 GB nodes, once the default) and `hpsl` (K40m GPUs); neither exists any more.

## Limits and scheduler

Live view: `sacctmgr -nP show assoc user=$USER format=account,qos,maxwall,grptres` and `sacctmgr -nP show qos format=name,maxjobspu`.

| Item | Usual value for student accounts |
|---|---|
| Account / QOS | `student` / `normal` |
| Running jobs | 2 per user (QOS `normal`). Higher QOSes `more-jobs` (3) and `longterm` (10) exist but must be granted by the admins |
| Walltime | 12 h per job (association `MaxWall`). Partitions have no default time and `OverTimeLimit` is 0: the job is killed at `-t` |
| GPUs / nodes in use | `GrpTRES gres/gpu=3,node=3`: at most 3 GPUs and 3 nodes across all running jobs |
| Memory | Per core (`CR_CPU_MEMORY`), default 1700 MB/core, capped by each partition's `MaxMemPerCPU` (about 1750 MB on `haswell` and `sprmcrogpu`, 4–8 GB on the single GPU nodes, 27 GB on the DGX partitions). [docs] says 2 GB/core: outdated |
| Cores | 1 per job by default, cgroup-enforced; use `-c` for threads, `-n` for tasks, `-N` for nodes |
| Job arrays | Up to 1001 elements (`MaxArraySize`) |
| Scheduling | Backfill. All priority weights are 0 and preemption is off: jobs start roughly in submit order, short jobs backfill into gaps, and running jobs are never preempted |
| Kill grace | `KillWait` 300 s between SIGTERM and SIGKILL at timeout or `scancel`: checkpoint on SIGTERM |
| Process limits | 60000 open files, 8 MB stack |

[docs] `squeue -u <user>` lists your jobs, `scancel <jobid>` cancels one, and batch output goes to `slurm-<jobid>.out` in the submit directory.

## Access

- Username is the UPB/Moodle ID (`firstname.lastnameNNNN`, the part of the UPB email before `@`).
- Login can require a browser device login at `https://login.upb.ro/auth/realms/UPB/device` or an OTP. An SSH key plus a ControlMaster socket avoids repeats. No VPN needed.
- [docs] X11 forwarding works (`ssh -X`), and `-o ServerAliveInterval=100` keeps long sessions alive.

## Storage

- `$HOME` is on the shared `/export` CephFS (about 270 TB in total) and has the same path on every node.
- **Home quotas by role: students 50 GB, professors 300 GB, others 20 GB.** Users over quota get their home directory deleted. There is no `quota` command: check with `du -sh ~`.
- Common space hogs: `~/.cache/pip`, `~/.cache/huggingface`, `~/.apptainer/cache`, conda packages, `.sif` images. `pip cache purge` and `apptainer cache clean` empty the first and third.
- No `/scratch`. Each compute node has a local disk holding `/tmp` (hundreds of GB) and a large `/dev/shm`. Both are node-local: delete job temp files at the end of the job.
- [docs] `/export/projects/<name>` holds project directories for research groups, extra space beyond home. The team coordinator grants access with POSIX ACLs:
  ```bash
  getfacl /export/projects/<name>
  setfacl -m u:<user>:rwx /export/projects/<name>/      # add -R for recursive
  setfacl -d -m u:<user>:rwx /export/projects/<name>/   # default ACL: new files inherit it
  setfacl -x u:<user> /export/projects/<name>/          # remove
  ```

## Network

- fep reaches the internet (PyPI, Hugging Face); compute nodes reach PyPI too, so installs and downloads work inside jobs.
- No InfiniBand on the `haswell` or `ucsx` nodes: multi-node MPI there runs over TCP. [docs] The MPI example used `module load mpi/openmpi-x86_64` and `mpirun --mca btl_tcp_if_include eth0 ./prog` with `sbatch -p haswell -n 5`; that module is no longer installed, so bring MPI in a container or build it in `$HOME`.

## Software

- Login node: Rocky Linux with `python3` + `pip3`, `gcc` (C only: no `g++`/`gfortran`), `make`, `cmake`, `git` (no `git-lfs`), `tmux`, `screen`, `vim`, `nano`, `htop`, `curl`, `wget`, `rsync`, `zip`/`unzip`. Check versions with `<tool> --version`.
- Missing: conda, Java, R, Julia, Jupyter, Docker, CUDA toolkit (`nvcc`), MPI, `sshfs`. Only base Environment Modules (`module avail` shows no software modules). Install Miniforge or a venv in `$HOME`, or use a container.
- GPU nodes: `nvidia-smi` works inside jobs (not on fep). The driver supports current CUDA releases; `CUDA_VISIBLE_DEVICES` lists the GPUs granted.

## Containers (Apptainer)

- `apptainer` (and the `singularity` alias) is installed on fep and the nodes.
- [docs] Run containers only on compute nodes: `apptainer run` is not allowed on fep.
- [docs] Images cannot be built on the cluster. Build locally with `apptainer build --fakeroot img.sif img.def` and copy the `.sif` to fep, or pull a ready image: `apptainer pull docker://<image>:<tag>`. `apptainer run|exec docker://...` pulls and caches on first use.
- [docs] GPU inside the container: request the GPU from Slurm, then add `--nv`:
  ```bash
  srun -p ucsx --gres gpu:1 -t 01:00:00 --pty bash
  apptainer exec --nv docker://nvidia/cuda:<tag> nvidia-smi
  ```
- [docs] Definition file shape: `Bootstrap: docker` / `From: <base image>`, then `%post` (install commands), `%environment` (exports), `%runscript` (default command).
- Pulled images and layers land in `~/.apptainer/cache` and count against the home quota.

## OpenStack VMs [docs]

For a long-running service or root access instead of batch jobs:
- Dashboard https://cloud.grid.pub.ro (Horizon), login with the institutional (LDAP) account. Typical student project quota: 4 vCPU, 4 GB RAM.
- Create an SSH key pair on fep (`ssh-keygen -t rsa -b 4096 -f ~/.ssh/id_openstack`) and import the public key under Project > Compute > Key Pairs; it must be chosen at VM creation. Password login does not work.
- Launch under Project > Compute > Instances: source "SCGC Template", a flavor such as `m1.medium`, network `vlan9`, your key pair. First boot can take ~10 minutes.
- VM IPs are private: connect from fep with `ssh -i ~/.ssh/id_openstack student@10.9.X.Y`.
- Ingress is open by default for 22, 80, 443, 8080, 3389 and 5901; other ports only from the `default` security group. A floating IP needs a private network plus a router to the external network `Net224`.
- CLI: download the OpenStack RC file from the dashboard, `source` it, log in with the device code at login.upb.ro, then `openstack server list`.
- Delete VMs when done.

## Not documented

Interconnect on the DGX/H200 nodes, backup policy (assume none), how to request a higher QOS or a project account, and a support contact. The guides' source repo is https://gitlab.cs.pub.ro/infrastructure/wiki.
