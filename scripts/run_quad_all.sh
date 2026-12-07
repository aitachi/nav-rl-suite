#!/usr/bin/env bash
# Quadruped locomotion protocol (per host: one algorithm across all skills).
# PPO uses 8 parallel envs; SAC/TD3 single env. Steps tuned to CPU budgets.
set -o pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-$PWD/.venv/bin/python}"
ALGO="${1:?usage: run_quad_all.sh <ppo|sac|td3>}"

case "$ALGO" in
  ppo) VEL=800000; JUMP=250000; ROLL=300000; NENV=8 ;;
  sac) VEL=300000; JUMP=150000; ROLL=200000; NENV=1 ;;
  td3) VEL=300000; JUMP=150000; ROLL=200000; NENV=1 ;;
  *) echo "unknown algo $ALGO"; exit 2 ;;
esac

for spec in "vel $VEL" "jump $JUMP" "roll $ROLL"; do
  set -- $spec; TASK=$1; STEPS=$2
  OUT="runs/${ALGO}_quad_${TASK}"
  if [ -f "$OUT/eval_metrics.json" ]; then
    echo "skip $OUT (already evaluated)"; continue
  fi
  OMP_NUM_THREADS=4 NAVRTL_TORCH_THREADS=4 \
    "$PY" -m nav_rl.train --algo "$ALGO" --task "$TASK" \
    --steps "$STEPS" --n-envs "$NENV" --seed 1 --out "$OUT" \
    > "logs/${ALGO}_quad_${TASK}.log" 2>&1
  "$PY" -m nav_rl.locomotion.evaluate_quad --run "$OUT" --episodes 20 \
    >> "logs/${ALGO}_quad_${TASK}.log" 2>&1
  tail -1 "logs/${ALGO}_quad_${TASK}.log"
done
echo "quad protocol complete for ${ALGO}"
