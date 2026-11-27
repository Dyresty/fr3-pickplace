#!/usr/bin/env bash
# Evaluates every checkpoint on seeds 0-99 and runs the exec-horizon sweep for BC H=8.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results logs
for s in 0 1 2; do
  $PY -m fr3_pickplace.evaluate --ckpt runs/bc_h1_s$s.pt --episodes 100 --exec 1 --out results/bc_h1_s$s.json > logs/eval_bc_h1_s$s.log 2>&1 &
  $PY -m fr3_pickplace.evaluate --ckpt runs/dp_h8_s$s.pt --episodes 100 --exec 4 --out results/dp_h8_s$s.json > logs/eval_dp_h8_s$s.log 2>&1 &
  for k in 1 2 4 8; do
    $PY -m fr3_pickplace.evaluate --ckpt runs/bc_h8_s$s.pt --episodes 100 --exec $k --out results/bc_h8_exec${k}_s$s.json > logs/eval_bc_h8_exec${k}_s$s.log 2>&1 &
  done
done
wait
