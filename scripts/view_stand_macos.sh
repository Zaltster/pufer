#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ ! -x "${ROOT_DIR}/.venv/bin/mjpython" ]]; then
  echo "Missing ${ROOT_DIR}/.venv/bin/mjpython"
  echo "Create the environment first:"
  echo "  cd ${ROOT_DIR}"
  echo "  uv venv --python 3.13 .venv"
  echo "  source .venv/bin/activate"
  echo "  uv pip install -e \".[dev]\""
  exit 1
fi

exec "${ROOT_DIR}/.venv/bin/mjpython" "${ROOT_DIR}/.venv/bin/pufer-view-stand" "$@"
