"""Two policies written from scratch in PyTorch.

BCPolicy        - MLP regression from state to a chunk of H future actions (H = 1 is plain BC).
DiffusionPolicy - DDPM over an action chunk, conditioned on the state, DDIM sampling at test time.
Both normalise inputs and outputs with statistics from the training set.
"""
import math
import numpy as np
import torch
import torch.nn as nn


def mlp(inp, hidden, out, layers=3):
    mods, d = [], inp
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.GELU()]
        d = hidden
    mods.append(nn.Linear(d, out))
    return nn.Sequential(*mods)


class Normalizer(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-3))

    def forward(self, x): return (x - self.mean) / self.std
    def inverse(self, x): return x * self.std + self.mean


class BCPolicy(nn.Module):
    def __init__(self, state_dim, act_dim, horizon, stats, hidden=256):
        super().__init__()
        self.H, self.A = horizon, act_dim
        self.s_norm = Normalizer(*stats["state"])
        self.net = mlp(state_dim, hidden, horizon * act_dim)

    def loss(self, state, actions):          # actions (B, H, A), already normalised range [-1, 1]
        pred = self.net(self.s_norm(state)).view(-1, self.H, self.A)
        return nn.functional.l1_loss(pred, actions)

    @torch.no_grad()
    def act(self, state):
        return self.net(self.s_norm(state)).view(-1, self.H, self.A).clamp(-1, 1)


class SinusoidalEmb(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t[:, None].float() * f[None]
        return torch.cat([a.sin(), a.cos()], -1)


class DiffusionPolicy(nn.Module):
    def __init__(self, state_dim, act_dim, horizon, stats, hidden=512, T=100):
        super().__init__()
        self.H, self.A, self.T = horizon, act_dim, T
        self.s_norm = Normalizer(*stats["state"])
        self.temb = nn.Sequential(SinusoidalEmb(64), nn.Linear(64, 128), nn.GELU())
        self.net = mlp(horizon * act_dim + state_dim + 128, hidden, horizon * act_dim, layers=4)
        # cosine noise schedule
        s = 0.008
        x = torch.linspace(0, T, T + 1)
        ac = torch.cos(((x / T) + s) / (1 + s) * math.pi / 2) ** 2
        ac = ac / ac[0]
        betas = (1 - ac[1:] / ac[:-1]).clamp(1e-4, 0.999)
        self.register_buffer("alpha_bar", torch.cumprod(1 - betas, 0))

    def eps(self, x_t, t, cond):
        h = torch.cat([x_t.flatten(1), cond, self.temb(t)], -1)
        return self.net(h).view(-1, self.H, self.A)

    def loss(self, state, actions):
        cond = self.s_norm(state)
        t = torch.randint(0, self.T, (actions.shape[0],), device=actions.device)
        noise = torch.randn_like(actions)
        ab = self.alpha_bar[t][:, None, None]
        x_t = ab.sqrt() * actions + (1 - ab).sqrt() * noise
        return nn.functional.mse_loss(self.eps(x_t, t, cond), noise)

    @torch.no_grad()
    def act(self, state, steps=10):
        cond = self.s_norm(state)
        B = cond.shape[0]
        x = torch.randn(B, self.H, self.A, device=cond.device)
        ts = torch.linspace(self.T - 1, 0, steps).long()
        for i, t in enumerate(ts):
            tt = torch.full((B,), int(t), device=cond.device)
            e = self.eps(x, tt, cond)
            ab = self.alpha_bar[t]
            x0 = ((x - (1 - ab).sqrt() * e) / ab.sqrt()).clamp(-1, 1)
            if i + 1 < len(ts):
                ab_prev = self.alpha_bar[ts[i + 1]]
                x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * e     # DDIM (eta = 0)
            else:
                x = x0
        return x


class SpatialSoftmax(nn.Module):
    """Feature maps (B, C, h, w) -> expected (x, y) image coordinate per channel, (B, 2C)."""
    def forward(self, f):
        B, C, h, w = f.shape
        p = f.flatten(2).softmax(-1).view(B, C, h, w)
        ys = torch.linspace(-1, 1, h, device=f.device); xs = torch.linspace(-1, 1, w, device=f.device)
        return torch.cat([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], -1)


class ImageEncoder(nn.Module):
    def __init__(self, out=64):
        super().__init__()
        def blk(i, o, s): return [nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.GELU()]
        self.conv = nn.Sequential(*blk(3, 32, 2), *blk(32, 32, 1), *blk(32, 64, 2), *blk(64, 64, 1),
                                  nn.Conv2d(64, 32, 1))                      # 96 -> 24 x 24 maps
        self.ss = SpatialSoftmax()
        self.fc = nn.Linear(64, out)

    def forward(self, x): return self.fc(self.ss(self.conv(x)))


def random_shift(x, pad=4):
    """Per-sample random translation of a (B, C, H, W) batch by up to `pad` pixels."""
    B, C, H, W = x.shape
    x = nn.functional.pad(x, (pad,) * 4, mode="replicate")
    ix = torch.randint(0, 2 * pad + 1, (B,), device=x.device); iy = torch.randint(0, 2 * pad + 1, (B,), device=x.device)
    ar = torch.arange(H, device=x.device)
    rows = (iy[:, None] + ar)[:, :, None].expand(B, H, W); cols = (ix[:, None] + ar)[:, None, :].expand(B, H, W)
    return x[torch.arange(B, device=x.device)[:, None, None], :, rows, cols].permute(0, 3, 1, 2)


class ImageBCPolicy(nn.Module):
    """Chunked behaviour cloning from two camera images plus robot-only proprioception
    (7 joint angles, gripper width, fingertip position). The cube and goal positions are NOT
    inputs; they have to be read off the images."""
    vision = True

    def __init__(self, state_dim, act_dim, horizon, stats, hidden=256, n_cams=2, aug_pad=4):
        super().__init__()
        self.aug_pad = aug_pad
        self.H, self.A, self.P, self.n_cams = horizon, act_dim, state_dim, n_cams
        self.s_norm = Normalizer(*stats["state"])
        self.enc = nn.ModuleList([ImageEncoder() for _ in range(n_cams)])
        self.net = mlp(state_dim + 5, hidden * 2, horizon * act_dim)
        # Localisation head: predicts cube xyz and goal xy (normalised) from the image features. It is
        # trained with a supervised loss (targets come from the simulator, training only) and its
        # output is an extra input of the action network, so at test time everything comes from pixels.
        self.aux_head = nn.Linear(64 * n_cams, 5)
        self.aux_norm = Normalizer(*stats["aux"])

    def features(self, state, img, aug):
        # img: (B, n_cams, H, W, 3) uint8
        x = img.permute(0, 1, 4, 2, 3).float() / 255.0 - 0.5
        f = [self.s_norm(state[:, :self.P])]
        for i, e in enumerate(self.enc):
            xi = x[:, i]
            f.append(e(random_shift(xi, self.aug_pad) if aug and self.aug_pad else xi))
        return torch.cat([f[0], self.aux_head(torch.cat(f[1:], -1))], -1)

    def loss(self, state, img, actions, aux=None, aux_w=1.0):
        f = self.features(state, img, True)
        # The action network only sees proprioception plus the image-predicted cube and goal position
        # (a perception bottleneck). Its loss does not reach the encoders; they learn from the aux loss.
        loss = nn.functional.l1_loss(self.net(torch.cat([f[:, :-5], f[:, -5:].detach()], -1)).view(-1, self.H, self.A), actions)
        if aux is not None and aux_w > 0:
            loss = loss + aux_w * nn.functional.l1_loss(f[:, -5:], self.aux_norm(aux))
        return loss

    @torch.no_grad()
    def aux_error(self, state, img, aux):
        """Mean absolute error in metres of the predicted cube and goal xy."""
        p = self.aux_norm.inverse(self.features(state, img, False)[:, -5:])
        return (p - aux).abs().mean(0)

    @torch.no_grad()
    def act(self, state, img):
        return self.net(self.features(state, img, False)).view(-1, self.H, self.A).clamp(-1, 1)


class PerceiveThenControl(nn.Module):
    """Modular vision policy: the image encoders of an ImageBCPolicy estimate the cube and goal position,
    and a state-based BC policy (trained on the true 17-D state) acts on proprioception plus that estimate."""
    vision = True

    def __init__(self, perceive, control):
        super().__init__()
        self.perceive, self.control, self.H, self.P = perceive, control, control.H, perceive.P

    @torch.no_grad()
    def act(self, state, img):
        f = self.perceive.features(state[:, :self.P], img, False)
        p = self.perceive.aux_norm.inverse(f[:, -5:])                       # cube xyz, goal xy
        goal = torch.cat([p[:, 3:5], torch.full_like(p[:, :1], 0.002)], -1)  # the goal marker height is fixed
        return self.control.act(torch.cat([state[:, :self.P], p[:, :3], goal], -1))
