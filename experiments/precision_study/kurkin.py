"""Kurkin et al.'s parity-check benchmarks (arXiv:2510.08476, Sec. 6 and App. H) at S = N and R = ceil(C).

Their setting: n = 12, 14, 16 bits, uniform over the null space of a two-row parity-check matrix, N = 2000
training strings; every generator of weight 1 to 6; |0...0> input; IQPopt's data-covariance initialization
without noise; Gaussian kernel with sigma = 1e-6 (each qubit in an observable with probability 1/2); Adam 1e-3,
10 000 iterations, 5 runs; exact TVD every 100 iterations. Their own runs use S = R = 1000.

Arms (2026-12-02):
  recipe  S = N, R = ceil(C); bf16 matrix products, fp32 accumulation and statistics, NVFP4 backward input
  fp32    S = N, R = ceil(C); every operation in fp32
  theirs  S = R = 1000 in fp32 (run only if the guideline arms look surprisingly good)
  exact   (2026-12-08) exact training: the gradient of L_N, every observable at its kernel weight and the circuit's
          exact moments (fp64); deterministic, so one seed per size and schedule. The reference for the gap on L_N.
L_N is the exact MMD^2 between the circuit and the N training strings under the training kernel (identity excluded).
"rescore" (2026-12-08) writes kurkin_runs/objective.csv: L_N at the final parameters of every run folder.
Parameters and Adam stay in fp64. C is exact: the pair average from the data's centred Gram matrix, the single
average over all 2^n observables by a Walsh-Hadamard transform.

Usage, from the repository root:  python -m experiments.precision_study.kurkin N_BITS ARM SEED
                                  python -m experiments.precision_study.kurkin rescore
Writes experiments/precision_study/kurkin_runs/kurkin-n{n}-{arm}-seed{seed}/ (run.npz, config.yaml, NOTE.md):
the TVD curve, the parameters every 1000 steps and at the end.
"""

import itertools
import os
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml

import iqp_cond as ciqp
from iqp_cond.exact import _phases, _walsh_hadamard
from iqp_cond.loss import _Entries, _mmd_from_entries, target_moments
from iqp_cond.operators import sample_nonidentity_masks_jax

from experiments.data_anchor.run import initial_params

jax.config.update("jax_enable_x64", True)
CHECKS = {12: ("111111110000", "000011111111"),
          14: ("11111111100000", "00000111111111"),
          16: ("1111111111000000", "0000001111111111")}
N_TRAIN, MAX_WEIGHT, SIGMA, LR, EVAL, SAVE = 2000, 6, 1e-6, 1e-3, 100, 1000
STEPS = int(os.environ.get("STEPS", 10_000))  # a smaller value for smoke tests only
# COSINE=1 (2026-12-02): Adam at LR with a cosine decay to zero over STEPS; run folders get the suffix "-cos".
COSINE = os.environ.get("COSINE") == "1"
# EQUAL=1 with COSINE (2026-12-06): theirs trains until its summed S R matches the guideline's over STEPS, the cosine
# spanning the longer run; run folders get the suffix "-cos-eq".
EQUAL = os.environ.get("EQUAL") == "1"
assert not EQUAL or COSINE
OUT = Path(__file__).parent / "kurkin_runs"
ARMS = {
    "recipe": dict(gemm_inputs="bf16", phases="bf16", cosines="bf16", ratios="bf16", statistics="fp32",
                   phase_gradient="nvfp4"),
    "fp32": dict(gemm_inputs="fp32", phases="fp32", cosines="fp32", ratios="fp32", statistics="fp32",
                 phase_gradient="fp32"),
}
ARMS["theirs"] = ARMS["fp32"]
ARMS["exact"] = dict(every="fp64, analytical kernel, exact moments")


def dataset(n):
    """The code's strings (the true law is uniform on them) and N_TRAIN draws, one fixed draw per n."""
    H = np.array([[int(c) for c in row] for row in CHECKS[n]])
    strings = np.array(list(itertools.product((0, 1), repeat=n)))
    code = strings[(strings @ H.T % 2 == 0).all(1)]
    rows = code[np.random.default_rng([n, 2000]).integers(0, len(code), N_TRAIN)]
    return code, rows.astype(np.float64)


def gram_constant(rows, p):
    """Exact C for the nonidentity law with bit probability p (scalar), from the rows."""
    N, n = rows.shape
    log_q = np.log1p(-2.0 * p) if p < 0.5 else -np.inf
    identity = (1.0 - p) ** n
    distance = rows @ (1 - rows).T + (1 - rows) @ rows.T
    gram = (np.exp(distance * log_q) if np.isfinite(log_q) else (distance == 0).astype(float)) - identity
    gram /= 1.0 - identity
    sums = gram.sum(1)
    pairs = (np.sum(gram**2) - 2.0 / N * np.sum(sums**2) + sums.sum() ** 2 / N**2) / N**2
    weight = (rows.astype(int) @ (1 << np.arange(n)))
    t = np.asarray(_walsh_hadamard(jnp.asarray(np.bincount(weight, minlength=2**n) / N), n)) * 2 ** (n / 2)
    bits = np.array([bin(a).count("1") for a in range(2**n)])
    law = p**bits * (1 - p) ** (n - bits)
    law[0] = 0.0
    law /= law.sum()
    return float(law @ (1.0 - t**2) ** 2 / pairs - 1.0)


def kernel_law(rows, p):
    """The training kernel's weight on every observable (identity excluded) and the data's moments t_a."""
    N, n = rows.shape
    weight = rows.astype(int) @ (1 << np.arange(n))
    t = np.asarray(_walsh_hadamard(jnp.asarray(np.bincount(weight, minlength=2**n) / N), n)) * 2 ** (n / 2)
    bits = np.array([bin(a).count("1") for a in range(2**n)])
    law = p**bits * (1 - p) ** (n - bits)
    law[0] = 0.0
    return law / law.sum(), t


def objective(theta, masks, n, law, t):
    """L_N: the exact MMD^2 between the circuit and the training strings under the training kernel. The phases
    sum_j theta_j (-1)^(g_j . z) are a Walsh-Hadamard transform of theta placed at the generators' bit masks."""
    phases = _walsh_hadamard(jnp.zeros(2**n).at[masks].add(theta), n) * 2 ** (n / 2)
    state = jnp.exp(1j * phases) / 2 ** (n / 2)
    q = jnp.abs(_walsh_hadamard(state, n)) ** 2
    mu = _walsh_hadamard(q.astype(jnp.float64), n) * 2 ** (n / 2)
    return jnp.sum(law * (mu - t) ** 2)


def tvd(theta, gens, n, code):
    """Exact TVD between the circuit's law and the uniform law on the code."""
    state = jnp.exp(1j * _phases(theta, gens, n, jnp.float64)) / 2 ** (n / 2)
    q = np.asarray(jnp.abs(_walsh_hadamard(state, n)) ** 2)
    truth = np.zeros(2**n)
    truth[code.astype(int) @ (1 << np.arange(n))] = 1.0 / len(code)
    return 0.5 * float(np.abs(q - truth).sum())


def main(n, arm, seed):
    code, rows = dataset(n)
    gens = np.array([[int(i in s) for i in range(n)] for w in range(1, MAX_WEIGHT + 1)
                     for s in itertools.combinations(range(n), w)])
    p = float(ciqp.operators.mmd_operator_probability(SIGMA))
    C = gram_constant(rows, p)
    S, R = (1000, 1000) if arm == "theirs" else (N_TRAIN, int(np.ceil(C)))
    law, t = (jnp.asarray(x) for x in kernel_law(rows, p))
    assert not EQUAL or arm in ("theirs", "exact")
    # exact with EQUAL (2026-12-08): the step count of theirs-cos-eq, its same-schedule reference
    steps = -(-STEPS * N_TRAIN * int(np.ceil(C)) // 10**6) if EQUAL else STEPS
    precision = None if arm == "exact" else ciqp.Precision(**ARMS[arm], gemm_accumulate="fp32", backward_accumulate="fp32", variant="split",
                               accumulation="hardware", rounding="nearest")
    encoder = ciqp.AngleEncoder(np.zeros((1, 1, n)), axes=("Y" * n,))  # zero angles: the input |0...0>
    G, rows_j = jnp.asarray(gens, jnp.float64), jnp.asarray(rows)

    @jax.jit
    def gradient(theta, key):
        mask_key, sample_key = jax.random.split(key)
        masks = sample_nonidentity_masks_jax(mask_key, R, n, SIGMA)[0]
        z = jax.random.bernoulli(sample_key, 0.5, (S, n)).astype(jnp.float64)
        means, squares = target_moments(rows_j[None], masks)
        entries = _Entries(masks[None], jnp.full((1, R), 1.0 / R), z[None, None], means, squares)
        return jax.value_and_grad(lambda th: _mmd_from_entries(th, G, encoder, (entries,), precision=precision).loss)(theta)

    if arm == "exact":
        masks = jnp.asarray(gens @ (1 << np.arange(n)))
        exact_gradient = jax.jit(jax.value_and_grad(lambda th: objective(th, masks, n, law, t)))
        gradient = lambda theta, key: exact_gradient(theta)  # noqa: E731

    theta = jnp.asarray(initial_params(gens, rows, 0.01))
    optimizer = optax.adam(optax.cosine_decay_schedule(LR, steps) if COSINE else LR)
    state = optimizer.init(theta)
    key = jax.random.key(seed)
    curve, saved, start = [], {}, time.time()
    for step in range(steps + 1):
        if step % EVAL == 0 or step == steps:
            curve.append((step, tvd(theta, gens, n, code), time.time() - start))
            print(f"step {step}: tvd {curve[-1][1]:.4f} ({curve[-1][2]:.0f} s)", flush=True)
        if step % SAVE == 0 or step == steps:
            saved[f"theta_{step}"] = np.asarray(theta)
        if step == steps:
            break
        key, sub = jax.random.split(key)
        loss, g = gradient(theta, sub)
        updates, state = optimizer.update(g, state)
        theta = optax.apply_updates(theta, updates)

    name = f"kurkin-n{n}-{arm}-seed{seed}" + ("-cos-eq" if EQUAL else "-cos" if COSINE else "")
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "run.npz", curve=np.array(curve), generators=gens, rows=rows, **saved)
    config = dict(n=n, arm=arm, seed=seed, S=S, R=R, C=C, N=N_TRAIN, max_weight=MAX_WEIGHT, sigma=SIGMA, lr=LR,
                  steps=steps, schedule="cosine decay to zero" if COSINE else "constant", eval_every=EVAL, precision=ARMS[arm], seconds=round(time.time() - start))
    (folder / "config.yaml").write_text(yaml.safe_dump(config))
    tv = np.array(curve)[:, 1]
    (folder / "NOTE.md").write_text(
        f"# {name}\n\nKurkin et al.'s {n}-bit parity-check benchmark (arXiv:2510.08476, App. H), Gaussian kernel "
        f"sigma = 1e-6, every generator up to weight 6 ({len(gens)} parameters), IQPopt covariance init, Adam 1e-3, "
        f"{steps} steps; S = {S}, R = {R} (C = {C:.1f}), arm '{arm}' {ARMS[arm]}; seed {seed} sets the draws of "
        f"observables and reference samples.\n\nExact TVD to the uniform law on the code: lowest {tv.min():.4f}, "
        f"final {tv[-1]:.4f}. Their Gaussian baseline (lowest, S = R = 1000): 0.378 / 0.620 / 0.733 at 12 / 14 / "
        f"16 bits.\n\nLoad: `z = np.load('run.npz')`; `z['theta_{steps}']` are the final parameters for "
        f"`z['generators']` (|0...0> input); `experiments.precision_study.kurkin.tvd(theta, generators, n, code)` "
        f"evaluates them, with `code = dataset(n)[0]`.\n")


def rescore():
    """L_N at the final parameters of every run folder, to kurkin_runs/objective.csv."""
    p = float(ciqp.operators.mmd_operator_probability(SIGMA))
    lines = ["run,n,steps,objective"]
    for n in (12, 14, 16):
        _, rows = dataset(n)
        law, t = (jnp.asarray(x) for x in kernel_law(rows, p))
        score = jax.jit(lambda th, masks: objective(th, masks, n, law, t))
        for folder in sorted(OUT.glob(f"kurkin-n{n}-*")):
            if not (folder / "run.npz").exists():
                continue
            z = np.load(folder / "run.npz")
            last = max(int(k[6:]) for k in z.files if k.startswith("theta_"))
            value = float(score(jnp.asarray(z[f"theta_{last}"]), jnp.asarray(z["generators"] @ (1 << np.arange(n)))))
            lines.append(f"{folder.name},{n},{last},{value:.10e}")
            print(lines[-1], flush=True)
    (OUT / "objective.csv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    rescore() if sys.argv[1] == "rescore" else main(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
