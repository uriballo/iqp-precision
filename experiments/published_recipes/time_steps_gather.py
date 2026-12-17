"""time_steps.py on the library's gathered parities (2026-12-06): the same eight cases, seconds per training step.

Library main (fast-parities, from 1efdb6b) builds the characters by gathering each generator's support spins and the
flips by a uint8 XOR, instead of the dense parity matmuls of 3df3413, which the paper's runs used. It takes that path
only when the generators are concrete at trace time, so make_step here closes over them; otherwise it is
batch2.make_step (same loss call, chunks and precision). Both settings run on the gathered path, so the ratio compares
one implementation. The CSV adds a "parities" column (gather, or dense with --dense, the same step with the generators
passed as a jit argument).

    PYTHONPATH=$LIB:. python -m experiments.published_recipes.time_steps_gather            (GPU; time_steps_gather.csv)
    PYTHONPATH=$LIB:. python -m experiments.published_recipes.time_steps_gather --smoke    (CPU; 12 qubits, 64 rows)
    PYTHONPATH=$LIB:. python -m experiments.published_recipes.time_steps_gather --check    (CPU; gather == dense, bitwise)
LIB: a library tree with gathered parities (fast-parities a27cf06 or later main).
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("COSINE", "1")
os.environ.setdefault("EQUAL", "1")

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.published_recipes import batch2
from experiments.published_recipes.time_steps import (
    RULE,
    BLOCK,
    MODELS,
    SETTINGS,
    SMOKE,
    TIMED,
    WARMUP,
    counts,
    row,
)
from experiments.published_recipes.time_steps import COLUMNS as DENSE_COLUMNS
from iqp_cond.loss import mmd

OUT = Path(__file__).parent / "time_steps_gather.csv"
COLUMNS = DENSE_COLUMNS[:3] + ("parities",) + DENSE_COLUMNS[3:]


def make_step(name: str, arm: str, S, R, gens_np: np.ndarray, n: int, gather: bool = True):
    """batch2.make_step (generators closed over) or, for the dense comparison, the generators passed as an argument;
    either step takes (params, data, key)."""
    if gather:
        return batch2.make_step(name, arm, S, R, gens_np, n)
    _, spin_sym, sigmas, *_ = batch2.DATASETS[name]
    precision = batch2.ARMS[arm][2]
    states = batch2.encoder(n, spin_sym)
    m = len(gens_np)
    sample_chunks = [batch2.chunk(s, m) for s in S]
    observable_chunks = [batch2.chunk(r, m) for r in R]

    def loss(params, gens, data, key):
        keys = jax.random.split(key, len(sigmas))
        values = [mmd(params, gens, states, data[None], keys[b], sigmas=(sigmas[b],), n_observables=R[b],
                      n_samples=S[b], precision=precision, sample_chunk=sample_chunks[b],
                      observable_chunk=observable_chunks[b]).loss for b in range(len(sigmas))]
        return sum(values) / len(values)

    gens = jnp.asarray(gens_np, jnp.float64)
    dense = jax.jit(jax.value_and_grad(loss))
    return (lambda params, data, key: dense(params, gens, data, key)), sample_chunks, observable_chunks


def setup(name: str, setting: str, smoke: bool):
    if smoke:
        _, _, _, scale, noise, _, _ = batch2.DATASETS[name]
        data_np = np.asarray(batch2._rows(name)[:SMOKE["rows"], :SMOKE["qubits"]], np.float64)
        params = batch2.initialize_from_data(batch2.local_gates(SMOKE["qubits"], 2), data_np, scale, noise)
    else:
        params, _, data_np = batch2.start(name, 666)
    N, n = data_np.shape
    S, R = counts(name, setting, N, SMOKE["published"] if smoke else batch2.THEIRS)
    return params, data_np, batch2.generators(n, batch2.DATASETS[name][0]), S, R


def time_case(name: str, setting: str, block: int, smoke: bool, gather: bool) -> dict:
    batch2.BLOCK_ELEMENTS = block
    if setting == "published":
        jax.config.update("jax_default_matmul_precision", "highest")
    params, data_np, gens_np, S, R = setup(name, setting, smoke)
    step, sample_chunks, observable_chunks = make_step(name, SETTINGS[setting], S, R, gens_np, data_np.shape[1],
                                                       gather)
    del gens_np
    data = jnp.asarray(data_np)
    optimizer = optax.adam(batch2.LEARNING_RATE)
    theta = jnp.asarray(params)
    opt_state = optimizer.init(theta)
    key = jax.random.PRNGKey(0)

    def iteration():
        nonlocal theta, opt_state, key
        clock = time.perf_counter()
        key, subkey = jax.random.split(key)
        value, grad = step(theta, data, subkey)
        updates, opt_state = optimizer.update(grad, opt_state, theta)
        theta = jax.block_until_ready(optax.apply_updates(theta, updates))
        float(value)
        return time.perf_counter() - clock

    first = iteration()
    for _ in range(SMOKE["warmup"] if smoke else WARMUP):
        iteration()
    times = [iteration() for _ in range(SMOKE["timed"] if smoke else TIMED)]
    stats = jax.devices()[0].memory_stats() or {}
    return dict(model=name, setting=setting, precision="batch2.RECIPE" if setting == "guideline" else "fp32-highest",
                parities="gather" if gather else "dense", S=S, R=R, sample_chunk=sample_chunks,
                observable_chunk=observable_chunks, block_elements=block, first_call_s=round(first, 2),
                median_s=float(np.median(times)), min_s=min(times), max_s=max(times),
                peak_GiB=round(stats["peak_bytes_in_use"] / 2**30, 2) if "peak_bytes_in_use" in stats else "",
                device=jax.devices()[0].device_kind)


def check() -> None:
    """Loss and gradient of the gathered step equal the dense step's bit for bit, in fp32 and the recipe, on a
    chunked tiny case (two sample chunks, so the checkpoint's recomputation runs)."""
    name = "dwave"
    for setting in SETTINGS:
        batch2.BLOCK_ELEMENTS = 2**12  # 12 qubits, m = 78: chunks of 32 rows
        params, data_np, gens_np, _, _ = setup(name, setting, smoke=True)
        S, R = [64] * 3, [16] * 3
        args = (jnp.asarray(params), jnp.asarray(data_np), jax.random.PRNGKey(3))
        out = {}
        for gather in (True, False):
            step, sample_chunks, _ = make_step(name, SETTINGS[setting], S, R, gens_np, data_np.shape[1], gather)
            out[gather] = jax.tree.map(np.asarray, step(*args))
        same = all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(out[True]), jax.tree.leaves(out[False])))
        print(f"{setting} ({'recipe' if setting == 'guideline' else 'fp32'}), sample_chunk {sample_chunks}: "
              f"loss {out[True][0]:.9g}, gather == dense bitwise: {same}", flush=True)
        assert same, setting


def main() -> None:
    smoke, gather = "--smoke" in sys.argv, "--dense" not in sys.argv
    if "--check" in sys.argv:
        return check()
    if sys.argv[1:2] == ["case"]:
        name, setting, block = sys.argv[2], sys.argv[3], int(sys.argv[4])
        print("RESULT " + json.dumps(time_case(name, setting, block, smoke, gather)), flush=True)
        return
    out = OUT.with_name(OUT.stem + ("_smoke" if smoke else "") + ("_dense" if not gather else "") + ("_joint" if RULE == "joint" else "") + ".csv")
    out.write_text(",".join(COLUMNS) + "\n")
    print(jax.devices(), flush=True)
    flags = ["--smoke"] * smoke + ["--dense"] * (not gather)
    for name in MODELS:
        for setting in SETTINGS:
            block = SMOKE["block"] if smoke else BLOCK.get(name, batch2.BLOCK_ELEMENTS)
            while True:
                command = [sys.executable, "-u", "-m", __spec__.name, "case", name, setting, str(block)]
                done = subprocess.run(command + flags, capture_output=True, text=True)
                print(done.stdout + done.stderr[-3000:], flush=True)
                results = [line[7:] for line in done.stdout.splitlines() if line.startswith("RESULT ")]
                if results:
                    with out.open("a") as handle:
                        handle.write(row(json.loads(results[0]), COLUMNS) + "\n")
                    break
                memory = "RESOURCE_EXHAUSTED" in done.stderr or "out of memory" in done.stderr.lower()
                if not memory or block <= 2**26:
                    print(f"{name} {setting}: failed (exit {done.returncode})", flush=True)
                    break
                block //= 2
                print(f"{name} {setting}: out of memory, retrying with BLOCK_ELEMENTS={block}", flush=True)
    print(out.read_text(), flush=True)


if __name__ == "__main__":
    main()
