#!/usr/bin/env bash
# Create the project virtualenv and install dependencies from requirements.txt.
#
# Usage:
#   ./setup.sh            # create/update .venv
#   ./setup.sh --force    # delete .venv and recreate it from scratch

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PROJECT_DIR}/.venv"
REQUIREMENTS="${PROJECT_DIR}/requirements.txt"
PYTHON="${PYTHON:-python3}"

if [[ "${1:-}" == "--force" && -d "${VENV_DIR}" ]]; then
    echo "==> Removing existing virtualenv at ${VENV_DIR}"
    rm -rf "${VENV_DIR}"
fi

if ! command -v "${PYTHON}" >/dev/null 2>&1; then
    echo "error: ${PYTHON} not found on PATH. Install Python 3 or set PYTHON=/path/to/python3" >&2
    exit 1
fi

if [[ ! -f "${REQUIREMENTS}" ]]; then
    echo "error: ${REQUIREMENTS} not found" >&2
    exit 1
fi

if [[ ! -d "${VENV_DIR}" ]]; then
    echo "==> Creating virtualenv at ${VENV_DIR} ($(${PYTHON} --version))"
    "${PYTHON}" -m venv "${VENV_DIR}"
else
    echo "==> Reusing existing virtualenv at ${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

echo "==> Upgrading pip tooling"
python -m pip install --upgrade pip setuptools wheel

echo "==> Installing dependencies from requirements.txt"
python -m pip install -r "${REQUIREMENTS}"

echo "==> Registering Jupyter kernel 'genomics-project'"
python -m ipykernel install --user --name genomics-project --display-name "Genomics Project" >/dev/null 2>&1 \
    || echo "    (skipped: ipykernel not available)"

echo
echo "Done. Activate the environment with:"
echo "    source .venv/bin/activate"
