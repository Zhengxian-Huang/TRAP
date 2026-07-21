#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

export MPLCONFIGDIR="${ROOT_DIR}/.cache/matplotlib"
mkdir -p "${MPLCONFIGDIR}"

TRAP_GRASPVLA_ENV="${TRAP_GRASPVLA_ENV:-graspvla}"

PYTHONPATH="${ROOT_DIR}/src" conda run -n "${TRAP_GRASPVLA_ENV}" \
  python -m trap.cli.attack --config configs/graspvla_patch.yaml "$@"
