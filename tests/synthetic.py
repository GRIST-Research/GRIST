"""Synthetic scenes only. No dataset content."""
import numpy as np
import torch


def urban(batch=2, agents=9, sigma=0.0, seed=0, curved=False, obstacles=4, lanes=12, items=6):
    g = np.random.default_rng(seed); t = np.array([-2, -1.5, -1, -.5, 0.]); H = np.zeros((batch, agents, 5, 5), "f4")
    for b in range(batch):
        for a in range(agents):
            th = 0. if a == 0 else g.normal(0, .2); v, acc = g.uniform(3, 10), g.uniform(-.5, .5); p0 = np.zeros(2) if a == 0 else g.uniform([-25, -8], [25, 8]); u = np.array([np.cos(th), np.sin(th)])
            H[b, a, :, :2] = p0 + np.outer(t * v + .5 * acc * t * t + (.15 * t ** 3 if curved else 0), u); H[b, a, :, 2] = 1; H[b, a, :, 3:] = u
    H[..., :2] += g.normal(0, sigma, H[..., :2].shape) if sigma else 0
    def poly(k):
        L = np.zeros((batch, k, 10, 4), "f4"); L[..., 0] = np.linspace(-10, 50, 10); L[..., 1] = g.uniform(-12, 12, (batch, k))[..., None]; L[..., 2] = 1; return L
    T = torch.tensor; Z = torch.zeros
    st = np.stack([g.uniform(3, 10, batch), g.normal(0, .5, batch), g.normal(0, .05, batch)], 1).astype("f4")
    return dict(H5=T(H), AS=T(np.tile(np.array([4.6, 1.9, 1.], "f4"), (batch, agents, 1))), state=T(st), O=Z(batch, obstacles, 6), OC=torch.full((batch, obstacles), 10), OM=Z(batch, obstacles, dtype=torch.bool),
                L=T(poly(lanes)), LF=Z(batch, lanes, 10), LM=torch.ones(batch, lanes, dtype=torch.bool), LE=torch.full((batch, lanes, 8), -1), ME=T(poly(items)), MEF=Z(batch, items, 11), MEM=torch.ones(batch, items, dtype=torch.bool), LX=Z(batch, lanes, 2))


def highway(batch=2, seed=0):
    g = np.random.default_rng(seed); n = 49; t = np.arange(-30, 1) * .1; H = np.zeros((batch, 31, n, 2), "f4"); lane = np.zeros((batch, 16, n), int)
    for b in range(batch):
        for a in range(n):
            l = 0 if a == 0 else g.integers(-1, 2); s0 = 0. if a == 0 else g.uniform(-60, 120); v = g.uniform(6, 12); H[b, :, a, 0] = 3.7 * l; H[b, :, a, 1] = s0 + v * t; lane[b, :, a] = 3 + l
    ok = np.ones((batch, 31, n), bool); T = torch.tensor
    meta = np.tile(np.array([2., 4.6, 0.], "f4"), (batch, n, 1))
    return dict(H=T(H[:, ::2]), valid=T(ok[:, ::2]), hlane=T(lane), vmeta=T(meta), H10_all_rel=T(H), v10_all=T(ok), macro_feat=torch.rand(batch, 7, 72, 10) * .5, seam80=torch.zeros(batch, 112, 12))
