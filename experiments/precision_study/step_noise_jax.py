"""The step's noises from its own masks x samples table, in JAX (2026-11-30; the every-step mask rule). The same closed
forms as validate_split.noises (verified there against brute force), for the unbiased pair estimator per mask,
L_a = (s1^2 - s2)/(S(S-1)) - 2 t_a s1/S, on the training step's own draws, so the step's gradient g comes with them:
M the masks' noise of the mean gradient, Q the samples' noise (leave-one-sample-out jackknife), W the mean per-mask
sample noise, M_K = (W - Q)/(R - 1) the mask-by-sample part of M.
"""

from functools import partial

import jax
import numpy as np
import jax.numpy as jnp


@partial(jax.jit, static_argnames=())
def table(theta, gens, masks, z, t):
    """(g, M, Q, W, M_K) for masks (R, n), samples z (S, n), the masks' data targets t (R,)."""
    S, R = z.shape[0], masks.shape[0]
    F = jnp.mod(masks @ gens.T, 2.0)
    C = 1.0 - 2.0 * jnp.mod(z @ gens.T, 2.0)
    phase = C @ (2.0 * F * theta[None, :]).T
    v, s = jnp.cos(phase), -2.0 * jnp.sin(phase)
    s1 = v.sum(0)
    G1 = (s.T @ C) * F
    G2 = ((2.0 * v * s).T @ C) * F
    ga = (2.0 * s1[:, None] * G1 - G2) / (S * (S - 1)) - 2.0 * (t / S)[:, None] * G1
    g = ga.mean(0)
    M = ((ga - g) ** 2).sum() / (R * (R - 1))
    K1, K2 = S - 1, (S - 1) * (S - 2)
    coef = (-2.0 * s1[None, :] + 4.0 * v) / K2 + 2.0 * t[None, :] / K1
    sc = s * coef
    delta = (-(2.0 / K2) * (v @ G1) + C * (sc @ F)) / R
    Q = (S - 1) / S * ((delta - delta.mean(0)) ** 2).sum()
    sq = ((4.0 / K2**2) * v**2 * (G1**2).sum(1)[None, :] - (4.0 / K2) * v * sc * (C @ (F * G1).T)
          + sc**2 * F.sum(1)[None, :])
    dbar = (-(2.0 / K2) * s1[:, None] * G1 + (sc.T @ C) * F) / S
    W = (S - 1) / (S * R) * (sq.sum() - S * (dbar**2).sum())
    return g, M, Q, W, (W - Q) / (R - 1)


@jax.jit
def _part(theta, gens, masks, z, t):
    """One chunk of masks: its per-mask gradients ga, its share of the per-sample sums for Q, and its W sums."""
    S = z.shape[0]
    F = jnp.mod(masks @ gens.T, 2.0)
    C = 1.0 - 2.0 * jnp.mod(z @ gens.T, 2.0)
    phase = C @ (2.0 * F * theta[None, :]).T
    v, s = jnp.cos(phase), -2.0 * jnp.sin(phase)
    s1 = v.sum(0)
    G1 = (s.T @ C) * F
    G2 = ((2.0 * v * s).T @ C) * F
    ga = (2.0 * s1[:, None] * G1 - G2) / (S * (S - 1)) - 2.0 * (t / S)[:, None] * G1
    K1, K2 = S - 1, (S - 1) * (S - 2)
    sc = s * ((-2.0 * s1[None, :] + 4.0 * v) / K2 + 2.0 * t[None, :] / K1)
    delta = -(2.0 / K2) * (v @ G1) + C * (sc @ F)
    sq = ((4.0 / K2**2) * v**2 * (G1**2).sum(1)[None, :] - (4.0 / K2) * v * sc * (C @ (F * G1).T)
          + sc**2 * F.sum(1)[None, :]).sum()
    dbar = (-(2.0 / K2) * s1[:, None] * G1 + (sc.T @ C) * F) / S
    return ga, delta, sq, (dbar**2).sum()


def table_chunked(theta, gens, masks, z, t, cells=2**25):
    """table() with the masks in chunks of at most `cells` / S (R and the chunk powers of two), so the S x R table
    never sits in memory at once; same outputs."""
    S, R = z.shape[0], masks.shape[0]
    size = min(R, 2 ** int(np.floor(np.log2(max(1, cells // S)))))
    parts = [_part(theta, gens, masks[lo:lo + size], z, t[lo:lo + size]) for lo in range(0, R, size)]
    ga = jnp.concatenate([p[0] for p in parts])
    delta = sum(p[1] for p in parts) / R
    g = ga.mean(0)
    M = ((ga - g) ** 2).sum() / (R * (R - 1))
    Q = (S - 1) / S * ((delta - delta.mean(0)) ** 2).sum()
    W = (S - 1) / (S * R) * (sum(p[2] for p in parts) - S * sum(p[3] for p in parts))
    return g, M, Q, W, (W - Q) / (R - 1)


@jax.jit
def _weighted(theta, gens, masks, w, z, t):
    """sum_a w_a ga over one chunk of masks (the per-mask gradients of table(), weighted)."""
    S = z.shape[0]
    F = jnp.mod(masks @ gens.T, 2.0)
    C = 1.0 - 2.0 * jnp.mod(z @ gens.T, 2.0)
    phase = C @ (2.0 * F * theta[None, :]).T
    v, s = jnp.cos(phase), -2.0 * jnp.sin(phase)
    G1 = (s.T @ C) * F
    G2 = ((2.0 * v * s).T @ C) * F
    ga = (2.0 * v.sum(0)[:, None] * G1 - G2) / (S * (S - 1)) - 2.0 * (t / S)[:, None] * G1
    return w @ ga


def gradient_all(theta, gens, masks, w, z, t, cells=2**25):
    """The step's gradient with every mask at its kernel weight w (infinite R) and the samples z (finite S)."""
    size = 2 ** int(np.floor(np.log2(max(1, cells // z.shape[0]))))
    return sum(_weighted(theta, gens, masks[lo:lo + size], w[lo:lo + size], z, t[lo:lo + size])
               for lo in range(0, masks.shape[0], size))
