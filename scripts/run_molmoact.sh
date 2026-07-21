#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

TRAP_MOLMOACT_ENV="${TRAP_MOLMOACT_ENV:-molmoact}"

PYTHONPATH="${ROOT_DIR}/src" conda run -n "${TRAP_MOLMOACT_ENV}" \
  python -m trap.cli.attack --config configs/molmoact_patch.yaml "$@"
