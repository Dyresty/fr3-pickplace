#!/usr/bin/env bash
# Trains bc H=1, bc H=8 and diffusion H=8 with 3 seeds each, in parallel.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
EPOCHS=${EPOCHS:-300}
for s in 0 1 2; do
  $PY -m fr3_pickplace.train --policy bc --horizon 1 --epochs $EPOCHS --seed $s --out runs/bc_h1_s$s.pt > logs/train_bc_h1_s$s.log 2>&1 &
  $PY -m fr3_pickplace.train --policy bc --horizon 8 --epochs $EPOCHS --seed $s --out runs/bc_h8_s$s.pt > logs/train_bc_h8_s$s.log 2>&1 &
  $PY -m fr3_pickplace.train --policy diffusion --horizon 8 --epochs $EPOCHS --seed $s --out runs/dp_h8_s$s.pt > logs/train_dp_h8_s$s.log 2>&1 &
done
wait
