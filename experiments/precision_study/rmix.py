"""Random mixture of anisotropic product laws over observables, the characteristic, non-isotropic and
non-Gaussian kernel of Fig. 3: an equal mixture of M product laws, each qubit of component m in the observable with
probability p_mi proportional to SPREAD^u_mi (u_mi ~ U(-1/2, 1/2), seed SEED), rescaled so every component has mean
observable weight b. Spec rmix<b>. The identity is excluded."""

import numpy as np

M, SPREAD, SEED = 4, 8.0, 0


def probs(b: float, n: int) -> np.ndarray:
    """(M, n) per-qubit inclusion probabilities, every row summing to b."""
    p = SPREAD ** np.random.default_rng(SEED).uniform(-0.5, 0.5, (M, n))
    p *= b / p.sum(1, keepdims=True)
    assert p.max() < 1, "a component puts a qubit in every observable"
    return p


def weights(b: float, X: np.ndarray) -> np.ndarray:
    """P(a) over the masks X (rows of 0/1), identity excluded and normalized."""
    p = probs(b, X.shape[1])
    w = np.mean([np.prod(np.where(X > 0, q, 1.0 - q), axis=1) for q in p], axis=0)
    w[(X.sum(1) == 0)] = 0.0
    return w / w.sum()


def draw(p: np.ndarray, rng: np.random.Generator, size: int) -> np.ndarray:
    """size masks from the mixture with rows p, identity not yet rejected."""
    return (rng.random((size, p.shape[1])) < p[rng.integers(len(p), size=size)]).astype(np.float64)
