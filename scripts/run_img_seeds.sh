#!/usr/bin/env bash
# Trains the image policy (perception bottleneck variant) for seeds 1 and 2, one after the other, and
# evaluates each end to end and as perception + state BC of the same seed. Seed 0 was run by hand.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
for s in 1 2; do
  $PY -m fr3_pickplace.train --policy imgbc --horizon 8 --data data/demos_img --epochs 100 --bs 128 --lr 3e-4 \
    --aug_pad 2 --aux_w 1.0 --val 25 --seed $s --resume --out runs/img_h8_v3_s$s.pt > logs/train_img_h8_v3_s$s.log 2>&1
  bash scripts/eval_img.sh runs/img_h8_v3_s$s.pt results/img_h8_v3_s$s.json
  CONTROL=runs/bc_h8_s$s.pt bash scripts/eval_img.sh runs/img_h8_v3_s$s.pt results/img_h8_v3_s${s}_modular.json
done
