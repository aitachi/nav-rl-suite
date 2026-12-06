#!/usr/bin/env bash
# Full experiment protocol executed on the wen01/wen02/wen03 cluster.
# Each host ran its algorithm; every run shares this exact entry point.
# Uses .venv/bin/python directly so a copied (non-activated) venv works.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-$PWD/.venv/bin/python}"

ALGO="${1:?usage: run_all.sh <ppo|sac|td3>}"
shift || true

for KIN in diff omni; do
  "$PY" -m nav_rl.train --algo "$ALGO" --kinematics "$KIN" \
    --n-envs 8 --seed 1 --out "runs/${ALGO}_${KIN}" "$@"
  "$PY" -m nav_rl.evaluate --run "runs/${ALGO}_${KIN}" --episodes 100
  "$PY" -m nav_rl.export_policy --run "runs/${ALGO}_${KIN}" \
    --out exports
done
echo "host protocol complete for ${ALGO}"
