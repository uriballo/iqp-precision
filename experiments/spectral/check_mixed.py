"""Checks of tcdq_mixed and PRECISION=mixed (potts.mixed_recipe), on the clock data at degree DEGREE.

1. precision=None is bit-identical to stock tcdq (pennylane2.labs.tcdq): loss and gradient, and 4 steps of
   training_iterator.
2. The Zadoff-Chu start is exactly uniform: every single-site moment of its output law vanishes (fp32 phases), and
   the bf16-rounded phases of the mixed arm move them by a printed amount.
3. Gradient cosine and relative error of the recipe against fp32 at S latents and R characters: forward roundings
   only, the NVFP4 backward only, and the full recipe, at parameter scales 1e-3 (the start) and 0.1; against the
   spread of the fp32 gradient across Monte Carlo keys.
4. fp32 and mixed estimators built in one process do not interfere (each gives the same bits before and after the
   other).
5. Each hook alone (gemm_inputs, phases, cosines, phase_gradient) against a reference from iqp-cond's software
   rounding (quantize, _rounder(native=False)), at parameter scale 0.1: the loss and gradient of the native hook must
   match the reference within TOLERANCE of the hook's own effect (reference minus fp32), and that effect must be
   nonzero. A cast XLA elided gives the fp32 result, so it fails here. phase_gradient has no native path (NVFP4 is
   emulated in both), so its check is that it changes the gradient and leaves the loss bit-identical to fp32.
Checks 1, 4 and 5 pass or fail; the script exits 1 on any failure.

Usage, from the repository root: python -m experiments.spectral.check_mixed [DEGREE] [S] [R]
(defaults 1, 10^4 = N, and 1562 = ceil(C_re) on a GPU or 256 on a CPU). PARAMS=<run folder> replaces the scale-0.1
parameters of checks 3 and 5 with the run's final parameters (DEGREE must be the run's).
"""

import os
import sys

os.environ.setdefault("N_ROWS", "10000")

import jax
import jax.numpy as jnp
import numpy as np

from . import potts as P
from .tcdq_mixed import QuditPrecision

jax.config.update("jax_default_matmul_precision", "highest")
DEGREE = int(sys.argv[1]) if len(sys.argv) > 1 else 1
S = int(sys.argv[2]) if len(sys.argv) > 2 else 10_000
R = int(sys.argv[3]) if len(sys.argv) > 3 else (1562 if jax.default_backend() == "gpu" else 256)
ROWS = jnp.asarray(P.load_rows("train"))
N_PARAMS, SINGLES = len(P.gate_dict(P.SITES, DEGREE)), P.SITES * 2 * DEGREE


def theta_at(std):
    pairs = std * jax.random.normal(jax.random.PRNGKey(0), (N_PARAMS - SINGLES,))
    singles = jnp.zeros(SINGLES) if std == 1e-3 else std * jax.random.normal(jax.random.PRNGKey(5), (SINGLES,))
    return jnp.concatenate([singles, pairs]).astype(jnp.float32)


def build_loss(precision, samples, ops, stock):
    """potts's loss from tcdq_mixed, or the same from stock tcdq."""
    if not stock:
        return P.loss(P.model(DEGREE, samples, precision)[0], P.MEAN_WEIGHT, ops)
    from pennylane2.labs.tcdq import QuditCircuitConfig, QuditMMDConfig, build_mmd_loss_hw, build_qudit_expval_func
    config = QuditCircuitConfig(dims=P.D, n_qudits=P.SITES, gates=P.gate_dict(P.SITES, DEGREE), n_samples=samples,
                                key=jax.random.PRNGKey(0), phase_fn=P.chu_phase)
    return build_mmd_loss_hw(build_qudit_expval_func(config), P.D, P.SITES, QuditMMDConfig(
        bandwidth=P.site_law(P.MEAN_WEIGHT)[1], n_ops=ops, graph_type="complete"))


def value_and_grad(precision, theta, key, samples=S, ops=R, stock=False):
    loss, dummy = build_loss(precision, samples, ops, stock), jnp.zeros(1)
    v, g = jax.jit(jax.value_and_grad(lambda t: loss(t, ROWS, key=key, phase_fn_params=dummy)))(theta)
    return float(v), np.asarray(g, np.float64)


def iterate(stock):
    import optax
    if stock:
        from pennylane2.labs.tcdq import TrainingOptions, training_iterator
    else:
        from .tcdq_mixed import TrainingOptions, training_iterator
    batch = next(training_iterator("Adam", build_loss(None, 512, 128, stock), optax.cosine_decay_schedule(1e-3, 4),
                                   dict(params=theta_at(0.1), target_data=ROWS, phase_fn_params=jnp.zeros(1)),
                                   TrainingOptions(unroll_steps=4, random_state=0)))
    return np.asarray(batch.params), np.asarray(batch.losses)


def same(a, b):
    return a[0] == b[0] and np.array_equal(a[1], b[1])


TOLERANCE = 1e-3
FAILURES = []


def check(label, ok):
    print(f"{label}: {'pass' if ok else 'FAIL'}")
    if not ok:
        FAILURES.append(label)


def theta_main():
    """Scale-0.1 parameters, or the PARAMS run's final parameters."""
    if os.environ.get("PARAMS"):
        return jnp.asarray(np.load(os.path.join(os.environ["PARAMS"], "run.npz"))["final_params"], jnp.float32)
    return theta_at(0.1)


def cos(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def main():
    print(f"degree {DEGREE}, S {S}, R {R}, N {len(ROWS)}, {jax.devices()}")
    recipe = P.mixed_recipe()
    key = jax.random.PRNGKey(1)

    # 1. precision=None against stock tcdq
    for std in (1e-3, 0.1):
        v0, g0 = value_and_grad(None, theta_at(std), key, 1024, 128)
        v1, g1 = value_and_grad(None, theta_at(std), key, 1024, 128, stock=True)
        check(f"1. std {std}: loss and gradient bit-identical to stock", v0 == v1 and np.array_equal(g0, g1))
    (p0, l0), (p1, l1) = iterate(False), iterate(True)
    check("1. training_iterator, 4 steps: parameters and losses bit-identical to stock",
          np.array_equal(p0, p1) and np.array_equal(l0, l1))

    # 2. the start
    z = jnp.arange(P.D)
    f = jax.vmap(lambda site: P.chu_phase(None, site[None]))(z)
    diffs = f[:, None] - f[(z[:, None] - z[None, :]) % P.D]  # [z, k]: f(z) - f(z - k)
    for name, rounded in (("fp32", diffs), ("bf16 phases", recipe.phases(diffs))):
        moments = np.abs(np.asarray(jnp.mean(jnp.exp(1j * rounded.astype(jnp.float32)), axis=0)))[1:]
        print(f"2. start, {name}: largest single-site moment |E omega^(k x)| over k != 0: {moments.max():.2e}")

    # 3. gradient error against fp32 and Monte Carlo spread
    forward = recipe._replace(phase_gradient=QuditPrecision().phase_gradient)
    backward = QuditPrecision(phase_gradient=recipe.phase_gradient)
    for std, theta in ((1e-3, theta_at(1e-3)), (0.1, theta_main())):
        v0, g0 = value_and_grad(None, theta, key)
        line = f"3. std {std}: fp32 loss {v0:.6g}"
        for name, precision in (("forward only", forward), ("backward only", backward), ("full", recipe)):
            v, g = value_and_grad(precision, theta, key)
            line += (f"; {name}: cos {cos(g, g0):.6f}, rel err {np.linalg.norm(g - g0) / np.linalg.norm(g0):.2e}, "
                     f"loss rel diff {abs(v - v0) / abs(v0):.1e}")
        print(line)
        others = [value_and_grad(None, theta, jax.random.PRNGKey(k))[1] for k in (2, 3, 4)]
        spread = np.mean([np.linalg.norm(g - g0) / np.linalg.norm(g0) for g in others])
        print(f"3. std {std}: fp32 gradient at other keys, mean rel diff {spread:.2f}, mean cos "
              f"{np.mean([cos(g, g0) for g in others]):.3f}")

    # 4. no interference
    theta = theta_at(0.1)
    a = value_and_grad(None, theta, key, 1024, 128)
    b = value_and_grad(recipe, theta, key, 1024, 128)
    check("4. fp32 and mixed in one process: each bit-identical before and after the other, and they differ",
          same(a, value_and_grad(None, theta, key, 1024, 128)) and same(b, value_and_grad(recipe, theta, key, 1024, 128))
          and a[0] != b[0])

    # 5. each hook, native against iqp-cond's software rounding
    lib = sys.modules["iqp_cond_precision"]  # loaded by mixed_recipe
    software = QuditPrecision(gemm_inputs=lambda x: lib.quantize(x, "bf16"), phases=lib._rounder("bf16", "split"),
                              cosines=lib._rounder("bf16", "split"), phase_gradient=recipe.phase_gradient)
    theta = theta_main()
    v0, g0 = value_and_grad(None, theta, key)
    for hook in QuditPrecision._fields:
        vn, gn = value_and_grad(QuditPrecision(**{hook: getattr(recipe, hook)}), theta, key)
        vs, gs = value_and_grad(QuditPrecision(**{hook: getattr(software, hook)}), theta, key)
        effect, error = np.linalg.norm(gs - g0), np.linalg.norm(gn - gs)
        loss_effect, loss_error = abs(vs - v0), abs(vn - vs)
        print(f"5. {hook}: gradient effect {effect:.3g}, native - software {error:.3g}; loss effect {loss_effect:.3g}, "
              f"native - software {loss_error:.3g}")
        if hook == "phase_gradient":
            check(f"5. {hook}: changes the gradient, loss bit-identical to fp32", effect > 0 and vn == v0)
        else:
            check(f"5. {hook}: native matches software within {TOLERANCE:g} of the effect",
                  effect > 0 and loss_effect > 0 and error <= TOLERANCE * effect
                  and loss_error <= TOLERANCE * loss_effect)
    if FAILURES:
        print(f"FAILED: {FAILURES}")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
