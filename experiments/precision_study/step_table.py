"""The parts of one step's gradient noise from the step's own masks x samples table (paper, Sec. IV and Eq. (crossed)).

``table_parts`` is the one-step two-way analysis of variance: A (mask part), sigma_1^2 (shared sample part) and B
(interaction) of one R x S table of per-sample, per-mask gradient terms, with the centring correction. Its plug-in parts
carry the second-order term of the exact variance; the effective parts at S are 1.5 v(S) - 0.5 v(S/2) (paper, App.
masks). Used by the variance-law check and by gamma_survey.py.
"""

import numpy as np


def values(params, gens, masks, z, spin_sym):
    """Per-sample values v (S, R), their derivative factors sp (S, R), the characters C (S, m) and flips F (R, m)."""
    F = np.mod(masks @ gens.T, 2.0)
    C = 1.0 - 2.0 * np.mod(z @ gens.T, 2.0)
    phase = C @ (2.0 * F * params[None, :]).T
    spin = 1.0
    if spin_sym:
        spin = 2.0 - np.mod(masks.sum(1), 2.0)[None, :] - 2.0 * np.mod(z.sum(1), 2.0)[:, None]
    return np.cos(phase) * spin, -2.0 * np.sin(phase) * spin, C, F


def table_parts(params, gens, masks, targets, z, spin_sym):
    """A, sigma_1^2, B of one R x S table: the one-step two-way analysis of variance with the centring correction
    (one_step_rstar.table_parts with the masks and their targets given)."""
    return table_parts_from_terms(*values(params, gens, masks, z, spin_sym), targets)


def table_parts_from_terms(v, s, C, F, targets):
    """table_parts from the per-sample values v (S, R) and derivative factors s (S, R) of any model whose per-sample
    gradient is d v(z, a) / d theta = s(z, a) C(z) * F_a, with characters C (S, m) and flips F (R, m)."""
    S, R = v.shape
    mu = v.mean(0)
    alpha = 2.0 * (mu - targets)
    beta = 2.0 * (v - mu[None, :])
    D = (s.T @ C) / S * F
    rows = alpha[:, None] * D
    cols = C * ((s * alpha[None, :]) @ F) / R + beta @ D / R
    grand = rows.mean(0)
    term1 = ((alpha[None, :] * s) ** 2 * F.sum(1)[None, :]).sum()
    cross = 2.0 * (alpha[None, :] * s * beta * (C @ (F * D).T)).sum()
    term3 = (beta**2 * (D**2).sum(1)[None, :]).sum()
    total = term1 + cross + term3 - R * S * grand @ grand
    ss_rows = S * ((rows - grand) ** 2).sum()
    ss_cols = R * ((cols - grand) ** 2).sum()
    ss_res = total - ss_rows - ss_cols
    ms_rows = ss_rows / (R - 1) + ((D**2).sum(1) * beta.var(0, ddof=1)).mean()
    ms_cols = ss_cols / (S - 1)
    ms_res = ss_res / ((R - 1) * (S - 1))
    return np.array([(ms_rows - ms_res) / S, (ms_cols - ms_res) / R, ms_res])
