#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

TRAP_INSTRUCTVLA_ENV="${TRAP_INSTRUCTVLA_ENV:-instructvla}"

PYTHONPATH="${ROOT_DIR}/src" conda run -n "${TRAP_INSTRUCTVLA_ENV}" \
  python -m trap.cli.attack --config configs/instructvla_patch.yaml "$@"
