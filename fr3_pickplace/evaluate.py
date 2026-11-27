import argparse, json
import numpy as np
import torch
from .env import PickPlaceEnv
from .policies import BCPolicy, DiffusionPolicy, ImageBCPolicy, PerceiveThenControl


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cls = {"bc": BCPolicy, "diffusion": DiffusionPolicy, "imgbc": ImageBCPolicy}[ck["policy"]]
    m = cls(ck["state_dim"], ck["act_dim"], ck["horizon"], ck["stats"]).to(device)
    m.load_state_dict(ck["model"]); m.eval()
    return m


def rollout(model, seed, exec_horizon, max_steps=250, video=None, camera="front"):
    env = PickPlaceEnv(max_steps=max_steps)
    obs = env.reset(seed=seed)
    frames, queue = [], []
    while True:
        if not queue:
            s = torch.tensor(obs["state"])[None]
            if getattr(model, "vision", False):
                img = torch.from_numpy(np.stack([env.render("front", (96, 96)), env.render("side", (96, 96))]))[None]
                chunk = model.act(s[:, :model.P], img)[0].numpy()
            else:
                chunk = model.act(s)[0].numpy()
            queue = list(chunk[:exec_horizon])
        if video is not None and env.t % 2 == 0:
            frames.append(env.render(camera, (360, 480)))
        obs, _, done, info = env.step(queue.pop(0))
        if done:
            return info["success"], env.t, frames


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--exec", type=int, default=0, help="actions executed per chunk (0 = whole chunk)")
    p.add_argument("--control", default="", help="state-based BC checkpoint to act on image-estimated cube/goal")
    p.add_argument("--out", default="")
    a = p.parse_args()
    torch.manual_seed(0)
    m = load(a.ckpt)
    if a.control:
        m = PerceiveThenControl(m, load(a.control))
    k = a.exec or m.H
    res = [rollout(m, a.seed0 + i, k)[:2] for i in range(a.episodes)]
    succ = np.array([r[0] for r in res]); n = len(succ); p_hat = succ.mean()
    z = 1.96; den = 1 + z * z / n
    centre = (p_hat + z * z / (2 * n)) / den
    half = z * np.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n)) / den
    out = {"ckpt": a.ckpt, "episodes": n, "successes": int(succ.sum()), "success_rate": float(p_hat),
           "wilson95": [float(centre - half), float(centre + half)], "exec_horizon": k,
           "mean_steps_success": float(np.mean([r[1] for r in res if r[0]] or [0])),
           "per_seed": succ.astype(int).tolist()}
    print(json.dumps({k_: v for k_, v in out.items() if k_ != "per_seed"}))
    if a.out:
        import os; os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
