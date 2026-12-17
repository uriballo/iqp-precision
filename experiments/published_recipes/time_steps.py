"""Wall-clock seconds per training step of the four large released models on one GPU, at two settings (2026-12-06).

  published   S = R = 1000 per bandwidth (batch2.THEIRS, their n_samples = n_ops, scale-free included), the library's
              fp32 preset with every matrix product at HIGHEST (jax_default_matmul_precision, so no TF32)
  guideline   S = N and R = max(2, ceil(C_joint / B)) per bandwidth (batch2's joint-total arm), batch2.RECIPE
C_joint is the value the joint-total runs used (joint_rank_exact, unweighted), so the sizes match those runs.

The step is the training runs' own: batch2.start (seed 666) for parameters and data, batch2.make_step (chunks from
batch2.chunk and BLOCK_ELEMENTS; MNIST at 2**30 as its cosine runs), then the Adam update.
Each case runs in its own process (an empty GPU): the first call (compilation), WARMUP steps, then the median of TIMED
steps, each ended by block_until_ready on the parameters. A case that runs out of memory is retried at half the block
budget (smaller chunks); the CSV records the budget and chunks used. Step budgets: the published steps
(batch2.DATASETS) and the equal-compute steps of the joint-total runs (batch2_long.budget with COSINE=1, EQUAL=1).

    PYTHONPATH=$LIB:. python -m experiments.published_recipes.time_steps            (GPU; writes time_steps.csv)
    PYTHONPATH=$LIB:. python -m experiments.published_recipes.time_steps --smoke    (CPU; 12 qubits, 64 rows)
"""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("COSINE", "1")  # batch2_long.budget: the large models' published and equal-compute budgets
os.environ.setdefault("EQUAL", "1")

import jax
import numpy as np
import optax

from experiments.published_recipes import batch2, batch2_long

MODELS = ("dwave", "genomic-805", "MNIST", "scale_free")
SETTINGS = {"published": "s-only", "guideline": "guideline"}  # setting -> batch2 arm whose precision make_step takes
# RULE (2026-12-06): "joint" draws ceil(C_joint) at every bandwidth (the paper's rule); "joint-total" a share of it
RULE = os.environ.get("RULE", "joint-total")
C_JOINT = {"dwave": 96.0, "genomic-805": 734.8, "MNIST": 312.6, "scale_free": 117.3}
BLOCK = {"MNIST": 2**30}
WARMUP, TIMED = 3, 20
SMOKE = dict(qubits=12, rows=64, published=16, block=2**9, warmup=1, timed=3)
OUT = Path(__file__).parent / "time_steps.csv"
COLUMNS = ("model", "setting", "precision", "S", "R", "S_R_per_step", "S_R_ratio", "sample_chunk", "observable_chunk",
           "block_elements", "first_call_s", "median_s", "min_s", "max_s", "peak_GiB", "published_steps",
           "equal_steps", "wall_published_h", "wall_equal_h", "device")


def counts(name: str, setting: str, N: int, published: int = batch2.THEIRS):
    B = len(batch2.DATASETS[name][2])
    if setting == "published":
        return [published] * B, [published] * B
    return [N] * B, [max(2, math.ceil(C_JOINT[name] / (B if RULE == "joint-total" else 1)))] * B


def time_case(name: str, setting: str, block: int, smoke: bool) -> dict:
    batch2.BLOCK_ELEMENTS = block
    if setting == "published":
        jax.config.update("jax_default_matmul_precision", "highest")
    if smoke:
        _, _, _, scale, noise, _, _ = batch2.DATASETS[name]
        data_np = np.asarray(batch2._rows(name)[:SMOKE["rows"], :SMOKE["qubits"]], np.float64)
        params = batch2.initialize_from_data(batch2.local_gates(SMOKE["qubits"], 2), data_np, scale, noise)
    else:
        params, _, data_np = batch2.start(name, 666)
    N, n = data_np.shape
    gens_np = batch2.generators(n, batch2.DATASETS[name][0])
    S, R = counts(name, setting, N, SMOKE["published"] if smoke else batch2.THEIRS)
    step, sample_chunks, observable_chunks = batch2.make_step(name, SETTINGS[setting], S, R, gens_np, n)
    data = jax.numpy.asarray(data_np)
    optimizer = optax.adam(batch2.LEARNING_RATE)
    theta = jax.numpy.asarray(params)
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
                S=S, R=R, sample_chunk=sample_chunks, observable_chunk=observable_chunks,
                block_elements=block, first_call_s=round(first, 2), median_s=float(np.median(times)),
                min_s=min(times), max_s=max(times),
                peak_GiB=round(stats["peak_bytes_in_use"] / 2**30, 2) if "peak_bytes_in_use" in stats else "",
                device=jax.devices()[0].device_kind)


def row(result: dict, columns=COLUMNS) -> str:
    name, S, R = result["model"], result["S"], result["R"]
    per_step = sum(s * r for s, r in zip(S, R))
    published = batch2.DATASETS[name][5]
    equal = batch2_long.budget(name, RULE, S, R) if result["setting"] == "guideline" else published
    result |= dict(S_R_per_step=per_step, S_R_ratio=round(per_step / (len(S) * batch2.THEIRS**2), 4),
                   published_steps=published, equal_steps=equal,
                   wall_published_h=round(result["median_s"] * published / 3600, 3),
                   wall_equal_h=round(result["median_s"] * equal / 3600, 3))
    return ",".join(f'"{result[c]}"' if isinstance(result[c], list) else str(result[c]) for c in columns)


def main() -> None:
    smoke = "--smoke" in sys.argv
    if sys.argv[1:2] == ["case"]:
        name, setting, block = sys.argv[2], sys.argv[3], int(sys.argv[4])
        print("RESULT " + json.dumps(time_case(name, setting, block, smoke)), flush=True)
        return
    out = OUT.with_name("time_steps_smoke.csv") if smoke else OUT
    out = out.with_name(out.stem + "_joint.csv") if RULE == "joint" else out
    out.write_text(",".join(COLUMNS) + "\n")
    print(jax.devices(), flush=True)
    for name in MODELS:
        for setting in SETTINGS:
            block = SMOKE["block"] if smoke else BLOCK.get(name, batch2.BLOCK_ELEMENTS)
            while True:
                command = [sys.executable, "-u", "-m", __spec__.name, "case", name, setting, str(block)]
                done = subprocess.run(command + ["--smoke"] * smoke, capture_output=True, text=True)
                print(done.stdout + done.stderr[-3000:], flush=True)
                results = [line[7:] for line in done.stdout.splitlines() if line.startswith("RESULT ")]
                if results:
                    with out.open("a") as handle:
                        handle.write(row(json.loads(results[0])) + "\n")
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
