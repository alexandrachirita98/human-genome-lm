#!/bin/bash
# Build the GPU env in a venv. No conda required.
#
# Run this INSIDE an interactive job, never on fep.
#   srun --partition=ucsx --gres=gpu:1 --cpus-per-task=8 --mem=32G \
#        --time=01:00:00 --pty bash
#   bash setup_cluster.sh
set -euo pipefail
cd "$(dirname "$0")"

ENV_DIR="${ENV_DIR:-$HOME/envs/dnalm}"
PYTHON="${PYTHON:-python3}"
CUDA_TAG="${CUDA_TAG:-cu121}"

# Refuse to run on the front end. Compiling wheels there is exactly what fep
# must not do, and pyBigWig compiles a C extension.
case "$(hostname)" in
  fep*) echo "FATAL: this is fep. Get an interactive job first." >&2; exit 1 ;;
esac

echo "host     $(hostname)"
echo "env      $ENV_DIR"
echo "python   $($PYTHON --version 2>&1)"
echo "cuda tag $CUDA_TAG"

$PYTHON - <<'PY' || exit 1
import sys
assert sys.version_info >= (3, 10), f"need python >= 3.10, have {sys.version}"
print(f"  interpreter OK: {sys.version.split()[0]}")
PY

# Probe the CUDA module names this cluster uses. Failures are harmless: the
# torch wheel ships its own CUDA runtime.
for m in libraries/cuda-13 libraries/cuda-13.1 libraries/cuda-12.1 cuda; do
  module load "$m" 2>/dev/null && { echo "  loaded module $m"; break; }
done

nvidia-smi --query-gpu=name,memory.total,driver_version \
           --format=csv,noheader || echo "  WARNING: no nvidia-smi"

if [[ ! -d "$ENV_DIR" ]]; then
  echo "→ creating venv"
  $PYTHON -m venv "$ENV_DIR"
fi
# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"
python -m pip install -q --upgrade pip

# The CUDA wheel, from PyTorch's index, not requirements.txt: that file
# describes the notebook environment and pins no torch at all.
echo "→ installing torch ($CUDA_TAG)"
python -m pip install -q torch --index-url "https://download.pytorch.org/whl/$CUDA_TAG"

echo "→ installing dnalm"
python -m pip install -q -e '.[train,dev]'

# ── the three gates ──────────────────────────────────────────────────────────
echo
echo "── verification ──"

# 1. CUDA. Without this you train on CPU for hours and never find out.
python - <<'PY' || exit 1
import torch
ok = torch.cuda.is_available()
print(f"  torch {torch.__version__}  cuda available: {ok}")
if ok:
    print(f"  device: {torch.cuda.get_device_name(0)}")
    print(f"  bf16 supported: {torch.cuda.is_bf16_supported()}")
assert ok, ("IMPORTANT: torch.cuda.is_available() is False: "
            "CPU wheel, or no --gres=gpu:1")
PY

# 2. The stage gates, same ones as the laptop. No data needed.
./tests/gate_all.sh || { echo "IMPORTANT: stage gates failed"; exit 1; }

# 3. The corpus, if it is built: the lowercase check on the real thing.
if [[ -f data/corpus/index.json ]]; then
python - <<'PY' || exit 1
import json
from pathlib import Path
idx = json.loads(Path("data/corpus/index.json").read_text())
tot = sum(c["length"] for c in idx["chroms"].values())
rf = sum(c["repeat_frac"] * c["length"] for c in idx["chroms"].values()) / tot
print(f"  corpus: {len(idx['chroms'])} chroms, {tot:,} bases, repeat_frac {rf:.3f}")
assert rf > 0.20, f"IMPORTANT: repeat fraction {rf:.3f}: the FASTA was uppercased"
PY
else
  echo "  (no corpus yet: ./run.sh corpus builds it)"
fi

echo
echo "env size: $(du -sh "$ENV_DIR" | cut -f1)        ← check against your quota"
echo "home used: $(du -sh "$HOME" | cut -f1)"
echo "OK: setup complete. Activate with:"
echo "    source $ENV_DIR/bin/activate"
