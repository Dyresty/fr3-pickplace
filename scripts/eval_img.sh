#!/usr/bin/env bash
# Usage: scripts/eval_img.sh runs/img_h8_s0.pt results/img_h8_s0.json
# Image rollouts are slow (rendering), so seeds 0-99 are split over 5 processes and merged.
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
tmp=results/_parts_$(basename "$2" .json); mkdir -p "$tmp"
for i in 0 1 2 3 4; do
  $PY -m fr3_pickplace.evaluate --ckpt "$1" ${CONTROL:+--control "$CONTROL"} --episodes 20 --seed0 $((i*20)) --exec 4 --out $tmp/p$i.json > /dev/null &
done
wait
$PY - "$tmp" "$2" <<'PY'
import json, sys, numpy as np
tmp, out = sys.argv[1:]
parts = [json.load(open(f"{tmp}/p{i}.json")) for i in range(5)]
s = np.array(sum([p["per_seed"] for p in parts], [])); n = len(s); ph = s.mean(); z = 1.96; d = 1 + z * z / n
c = (ph + z * z / (2 * n)) / d; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
r = {"ckpt": parts[0]["ckpt"], "episodes": n, "successes": int(s.sum()), "success_rate": float(ph),
     "wilson95": [float(c - h), float(c + h)], "exec_horizon": 4, "per_seed": s.tolist()}
json.dump(r, open(out, "w")); print(out, r["successes"], "/", n)
PY
rm -r "$tmp"
