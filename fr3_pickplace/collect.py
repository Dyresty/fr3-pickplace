"""Collect demonstrations with the scripted expert.

Executed actions get Gaussian noise so the demos visit states around the ideal path (the policy
then sees how the expert recovers); the stored label is always the clean expert action.
Only successful episodes are kept.
"""
import argparse, os
from multiprocessing import Pool
import numpy as np
from .env import PickPlaceEnv
from .expert import ScriptedExpert


def run_episode(args):
    seed, noise, images = args
    env = PickPlaceEnv(max_steps=250)
    expert = ScriptedExpert()
    rng = np.random.default_rng(seed + 10_000)
    obs = env.reset(seed=seed)
    S, A, I = [], [], []
    while True:
        a = expert.act(obs["state"])
        S.append(obs["state"]); A.append(a)
        if images:
            I.append(np.stack([env.render("front", (96, 96)), env.render("side", (96, 96))]))
        a_exec = a.copy()
        if expert.phase not in (2, 6):
            a_exec[:3] += rng.normal(0, noise, 3)
        obs, _, done, info = env.step(a_exec)
        if done:
            break
    return seed, info["success"], np.array(S), np.array(A), (np.array(I) if images else None)


def collect_images(jobs, a):
    """Image demos are too big to hold in memory: frames are streamed to <out>/images.u8
    (uint8, shape (N, 2, 96, 96, 3), cameras front and side) and the rest goes to <out>/demos.npz."""
    os.makedirs(a.out, exist_ok=True)
    S, A, lens, seeds, n, tried = [], [], [], [], 0, 0
    with Pool(a.workers) as pool, open(os.path.join(a.out, "images.u8"), "wb") as f:
        for seed, ok, s, act, img in pool.imap(run_episode, jobs):
            tried += 1
            if ok:
                f.write(np.ascontiguousarray(img).tobytes())
                S.append(s); A.append(act); lens.append(len(s)); seeds.append(seed); n += len(s)
            if tried % 25 == 0:
                print(f"{tried}/{len(jobs)} tried, {len(lens)} kept, {n} frames", flush=True)
            if len(lens) >= a.keep:
                pool.terminate(); break
    np.savez(os.path.join(a.out, "demos.npz"), states=np.concatenate(S), actions=np.concatenate(A),
             ep_lens=np.array(lens), seeds=np.array(seeds))
    print(f"kept {len(lens)}/{tried} episodes, frames {n} -> {a.out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--noise", type=float, default=0.15)
    p.add_argument("--images", action="store_true")
    p.add_argument("--seed0", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--keep", type=int, default=10**9, help="image mode: stop after this many kept episodes")
    p.add_argument("--out", default="data/demos.npz", help="npz file, or a directory with --images")
    a = p.parse_args()
    jobs = [(a.seed0 + i, a.noise, a.images) for i in range(a.episodes)]
    if a.images:
        collect_images(jobs, a)
        return
    with Pool(a.workers) as pool:
        results = pool.map(run_episode, jobs, chunksize=2)
    kept = [r for r in results if r[1]]
    print(f"kept {len(kept)}/{len(results)} episodes")
    states = np.concatenate([r[2] for r in kept]); actions = np.concatenate([r[3] for r in kept])
    lens = np.array([len(r[2]) for r in kept])
    out = dict(states=states, actions=actions, ep_lens=lens, seeds=np.array([r[0] for r in kept]))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, **out)
    print("frames", len(states), "mean ep len", lens.mean(), "->", a.out)


if __name__ == "__main__":
    main()
