#!/usr/bin/env bash
# Off-policy protocol (SAC/TD3): both kinematics trained IN PARALLEL.
# The thread cap is essential — see train.py note.
set -o pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-$PWD/.venv/bin/python}"
ALGO="${1:?usage: run_parallel.sh <sac|td3>}"

for KIN in diff omni; do
  OMP_NUM_THREADS=4 NAVRTL_TORCH_THREADS=4 \
    "$PY" -m nav_rl.train --algo "$ALGO" --kinematics "$KIN" \
    --n-envs 1 --steps 200000 --seed 1 --out "runs/${ALGO}_${KIN}" \
    > "logs/${ALGO}_${KIN}.log" 2>&1 &
  echo "launched ${ALGO}_${KIN} pid=$!"
done
wait
for KIN in diff omni; do
  "$PY" -m nav_rl.evaluate --run "runs/${ALGO}_${KIN}" --episodes 100
  "$PY" -m nav_rl.export_policy --run "runs/${ALGO}_${KIN}" --out exports
done
echo "host protocol complete for ${ALGO}"
