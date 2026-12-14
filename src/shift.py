"""Déplacements entiers, avec fond noir et sans bouclage."""
import numpy as np


def shift(x, dx=0, dy=0):
    h, w = x.shape[-2:]
    y = np.zeros_like(x)
    if abs(dx) < w and abs(dy) < h:
        y[..., max(dy, 0):min(h, h+dy), max(dx, 0):min(w, w+dx)] = (
            x[..., max(-dy, 0):min(h, h-dy), max(-dx, 0):min(w, w-dx)])
    return y


def random_shift(x, rng, radius=4):
    offsets = rng.integers(-radius, radius+1, size=(len(x), 2))
    out = np.empty_like(x)
    groups = (offsets[:, 0]+radius)*(2*radius+1) + offsets[:, 1]+radius
    for g in np.unique(groups):
        dx, dy = (n-radius for n in divmod(int(g), 2*radius+1))
        sel = np.flatnonzero(groups == g)
        out[sel] = shift(x[sel], dx, dy)
    return out
