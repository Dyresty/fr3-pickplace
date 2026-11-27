import argparse, json, os, time
import numpy as np
import torch
from .policies import BCPolicy, DiffusionPolicy, ImageBCPolicy

PROPRIO = 11   # joint angles (7), gripper width, fingertip xyz: the part of the state a robot knows without vision


def make_chunks(states, actions, ep_lens, H):
    """For every frame, the next H actions (padded with the last action of the episode)."""
    idx, out_a, start = [], [], 0
    for L in ep_lens:
        A = actions[start:start + L]
        pad = np.concatenate([A, np.repeat(A[-1:], H - 1, 0)])
        for t in range(L):
            out_a.append(pad[t:t + H])
        start += L
    return np.array(out_a, dtype=np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", choices=["bc", "diffusion", "imgbc"], required=True)
    p.add_argument("--horizon", type=int, default=8)
    p.add_argument("--data", default="data/demos.npz", help="npz file, or a directory (image demos)")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--episodes", type=int, default=0, help="use only the first N demos (0 = all)")
    p.add_argument("--aug_pad", type=int, default=4, help="image policy: random shift in pixels (0 = off)")
    p.add_argument("--aux_w", type=float, default=1.0, help="image policy: weight of the cube/goal localisation loss")
    p.add_argument("--val", type=int, default=0, help="image policy: hold out the last N demos for monitoring")
    p.add_argument("--resume", action="store_true", help="continue from <out>.resume if it exists")
    p.add_argument("--save_every", type=int, default=5, help="epochs between resume checkpoints")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    vis = a.policy == "imgbc"
    d = np.load(os.path.join(a.data, "demos.npz") if vis else a.data)
    states, actions, lens = d["states"], d["actions"], d["ep_lens"]
    if a.episodes:
        lens = lens[:a.episodes]; n = lens.sum(); states, actions = states[:n], actions[:n]
    chunks = make_chunks(states, actions, lens, a.horizon)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if vis:
        AUX = states[:, [11, 12, 13, 14, 15]].copy()   # cube xyz, goal xy: training targets only, never inputs
        states = states[:, :PROPRIO]
        img = np.fromfile(os.path.join(a.data, "images.u8"), dtype=np.uint8).reshape(-1, 2, 96, 96, 3)[:len(states)]
        IMG = torch.from_numpy(img).to(dev); del img
    ntr = int(lens[:len(lens) - a.val].sum()) if vis else len(states)   # frames of the training demos
    stats = {"state": (states[:ntr].mean(0), states[:ntr].std(0))}
    if vis: stats["aux"] = (AUX[:ntr].mean(0), AUX[:ntr].std(0))
    cls = {"bc": BCPolicy, "diffusion": DiffusionPolicy, "imgbc": ImageBCPolicy}[a.policy]
    kw = {"aug_pad": a.aug_pad} if vis else {}
    model = cls(states.shape[1], actions.shape[1], a.horizon, stats, **kw).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    S = torch.tensor(states, device=dev); C = torch.tensor(chunks, device=dev)
    if vis: AUX = torch.tensor(AUX, device=dev)
    n = ntr; steps = a.epochs * (n // a.bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    print(f"{a.policy} H={a.horizon} demos={len(lens)} frames={n} device={dev}", flush=True)
    t0 = time.time(); start = 0; rpath = a.out + ".resume"
    if a.resume and os.path.exists(rpath):
        r = torch.load(rpath, map_location=dev, weights_only=False)
        model.load_state_dict(r["model"]); opt.load_state_dict(r["opt"]); sched.load_state_dict(r["sched"])
        start = r["epoch"] + 1
        print(f"resumed from {rpath} at epoch {start}", flush=True)
    for ep in range(start, a.epochs):
        perm = torch.randperm(n, device=dev); tot = 0.0
        for i in range(n // a.bs):
            b = perm[i * a.bs:(i + 1) * a.bs]
            loss = model.loss(S[b], IMG[b], C[b], AUX[b], a.aux_w) if vis else model.loss(S[b], C[b])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        if ep % a.save_every == a.save_every - 1 and ep < a.epochs - 1:
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "epoch": ep}, rpath + ".tmp")
            os.replace(rpath + ".tmp", rpath)
        if ep % 5 == 0 or ep == a.epochs - 1:
            msg = f"epoch {ep:3d} loss {tot / (n // a.bs):.4f}  {time.time() - t0:.0f}s"
            if vis and a.val:
                model.eval(); v = slice(n, len(S)); ve, vl = [], []
                with torch.no_grad():
                    for j in range(n, len(S), 512):
                        sl = slice(j, min(j + 512, len(S)))
                        ve.append(model.aux_error(S[sl], IMG[sl], AUX[sl]) * (sl.stop - sl.start))
                        vl.append(torch.nn.functional.l1_loss(model.act(S[sl], IMG[sl]), C[sl]).item() * (sl.stop - sl.start))
                e = torch.stack(ve).sum(0) / (len(S) - n) * 100
                msg += f"  val chunk-L1 {sum(vl) / (len(S) - n):.4f}  val cube/goal xy err cm {e[:3].mean():.2f}/{e[3:].mean():.2f}"
                model.train()
            print(msg, flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"model": model.state_dict(), "policy": a.policy, "horizon": a.horizon,
                "stats": stats, "state_dim": states.shape[1], "act_dim": actions.shape[1]}, a.out)


if __name__ == "__main__":
    main()
