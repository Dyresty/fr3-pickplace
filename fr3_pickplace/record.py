import argparse, imageio
import torch
from .evaluate import load, rollout
from .policies import PerceiveThenControl

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--seed", type=int, default=0)
p.add_argument("--control", default="")
p.add_argument("--exec", type=int, default=4); p.add_argument("--out", default="media/rollout.mp4")
a = p.parse_args()
torch.manual_seed(0)
m = load(a.ckpt)
if a.control:
    m = PerceiveThenControl(m, load(a.control))
ok, steps, frames = rollout(m, a.seed, a.exec, video=True, camera="side")
import os; os.makedirs(os.path.dirname(a.out), exist_ok=True)
imageio.mimsave(a.out, frames, fps=25)
print("success", ok, "steps", steps, "->", a.out)
