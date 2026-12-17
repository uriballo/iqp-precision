"""Hardware-agnostic cost of one training step (2026-12-06): operations, transcendentals, bytes moved and bit operations
(BOPs) of batch2.make_step for the four large released models, published counts and guideline, in three formats.

The analytic count follows make_step's data flow kernel by kernel (cost_model.md lists them); --hlo checks it against
XLA's compile-only cost analysis of the real fp32 step on CPU (no buffers allocated, no training), every scan unrolled
because XLA's cost analysis counts a while-loop body once.

    PYTHONPATH=$LIB:. python -m experiments.published_recipes.cost_model           (analytic tables, markdown)
    PYTHONPATH=$LIB:. python -m experiments.published_recipes.cost_model --hlo     (adds the compile-only check)
    PYTHONPATH=$MAIN:. python -m experiments.published_recipes.cost_model --gather [--hlo]   (main's gathered parities)
LIB: the guideline-s-n-r-c library tree (3df3413; the guideline-rename worktree differs only in docstrings). MAIN: a
tree with gathered parities (fast-parities a27cf06).
"""

import functools
import math
import os
import sys

os.environ.setdefault("COSINE", "1")  # batch2_long.budget: the published and equal-compute step budgets
os.environ.setdefault("EQUAL", "1")

from experiments.published_recipes import batch2, batch2_long
from experiments.published_recipes.time_steps import BLOCK, C_JOINT, MODELS

RULE = os.environ.get("RULE", "joint-total")  # 2026-12-06: the paper's rule is "joint"
SHAPES = {"dwave": (10000, 484), "genomic-805": (3338, 805), "MNIST": (50000, 784), "scale_free": (20000, 1000)}
MEASURED = {  # GPU median step seconds (time_steps.csv): published fp32, guideline mixed
    "dwave": (0.100, 0.287), "genomic-805": (0.260, 0.485), "MNIST": (0.434, 3.85), "scale_free": (1.93, 3.13)}
# Bytes per element of each array and bits per operand of each product. Z, G: the parity GEMMs' 0/1 inputs; C: the
# characters (S, m); F: the flips (R, m); phase: phases (S, R); dphase: the phase gradient; C_back: C as the backward
# GEMM reads it. Bits: (A, B) operand widths of the parity GEMMs, the forward phase GEMM, the backward phase GEMM.
FORMATS = {
    "fp32": dict(Z=4, G=4, C=4, F=4, phase=4, dphase=4, C_back=4, parity=(32, 32), forward=(32, 32), backward=(32, 32)),
    "bf16": dict(Z=2, G=2, C=2, F=2, phase=2, dphase=2, C_back=2, parity=(16, 16), forward=(16, 16), backward=(16, 16)),
    # bf16 forward; NVFP4 phase gradient (4 bits + an fp8 scale per 16 elements); the library casts C to fp4 for the
    # scaled product (_scaled_product), so the backward is 4 x 4 bits; fp32 accumulation (not in BOPs)
    "mixed": dict(Z=2, G=2, C=2, F=2, phase=2, dphase=0.5625, C_back=2, parity=(16, 16), forward=(16, 16),
                  backward=(4, 4)),
    # the mixed recipe as the library ran it on the GPU: parity GEMMs in fp32 (TF32 under default precision), and no
    # fp4 product, so the backward multiplies the NVFP4-rounded gradient by C in fp32
    "mixed-as-run": dict(Z=4, G=4, C=2, F=2, phase=2, dphase=4, C_back=4, parity=(32, 32), forward=(16, 16),
                       backward=(32, 32)),
}
RATIO_BITS, TARGET_BITS = (32, 32), (64, 64)  # ratio einsum (fp32 at HIGHEST) and target parities (fp64): every format


def sizes(name: str, setting: str):
    """Per bandwidth S, R, m, n, N, sample chunk, observable chunk, as time_steps runs them."""
    N, n = SHAPES[name]
    m = n + n * (n - 1) // 2
    B = len(batch2.DATASETS[name][2])
    share = 1 if RULE == "joint" else B  # RULE=joint: ceil(C_joint) at every bandwidth; joint-total: a share of it
    S, R = (batch2.THEIRS, batch2.THEIRS) if setting == "published" else (N, max(2, math.ceil(C_JOINT[name] / share)))
    batch2.BLOCK_ELEMENTS = BLOCK.get(name, 2**29)
    return S, R, m, n, N, B, batch2.chunk(S, m), batch2.chunk(R, m)


def steps(name: str, setting: str) -> tuple[int, int]:
    """Published step budget and the equal-compute budget (the guideline's, batch2_long.budget)."""
    S, R, *_, B, _, _ = sizes(name, setting)
    published = batch2.DATASETS[name][5]
    return published, published if setting == "published" else batch2_long.budget(name, RULE, [S] * B, [R] * B)


def analytic(name: str, setting: str, w: dict) -> dict:
    """Per-step totals over the B bandwidths. Chunked samples run a jax.checkpoint per block (forward, then recompute
    and backward); unchunked steps save the forward's residuals. The last sample block is padded to a whole chunk."""
    S, R, m, n, N, B, s_chunk, r_chunk = sizes(name, setting)
    s, r = s_chunk or S, r_chunk or R
    kS, kR = -(-S // s), -(-R // r)
    remat = s_chunk is not None or r_chunk is not None
    t = dict(flops=0.0, trans=0.0, bytes=0.0, bops=0.0, bytes_C=0.0, bytes_F=0.0, bytes_G=0.0, flops_parity=0.0)

    def gemm(macs, bits, bytes_in, bytes_out):
        t["flops"] += 2 * macs
        t["bops"] += macs * bits[0] * bits[1]
        t["bytes"] += bytes_in + bytes_out

    def move(key, nbytes):
        t[key] += nbytes
        t["bytes"] += nbytes

    def forward_block():
        # C: Z (s, n) @ G.T into fp32 parities, then 1 - 2 mod(., 2) into C
        gemm(s * n * m, w["parity"], s * n * w["Z"], 0)
        t["flops_parity"] += 2 * s * n * m
        move("bytes_G", m * n * w["G"])
        move("bytes_C", s * m * 4 * 2 + s * m * w["C"])  # parities written and read, C written
        t["flops"] += 3 * s * m
        # F: A (r, n) @ G.T, mod 2, times -2 theta
        gemm(r * n * m, w["parity"], r * n * w["Z"], 0)
        move("bytes_G", m * n * w["G"])
        move("bytes_F", r * m * 4 * 2 + r * m * w["F"] + m * 8)
        t["flops"] += 3 * r * m
        # phases: C @ F.T, C and F read
        gemm(s * r * m, w["forward"], 0, s * r * w["phase"])
        move("bytes_C", s * m * w["C"])
        move("bytes_F", r * m * w["F"])
        # amplitude ratios: (3, s, n) features @ A.T at HIGHEST in fp32, three (s, r) outputs
        gemm(3 * s * r * n, RATIO_BITS, 3 * s * n * 4 + r * n * 4, 3 * s * r * 4)
        t["trans"] += s * n  # log of the per-qubit amplitudes, feeding the features

    def values():  # ratio * cos(phase), the two per-mask sums
        t["bytes"] += s * r * (w["phase"] + 3 * 4)
        t["trans"] += 2 * s * r  # cos, exp
        t["flops"] += 10 * s * r

    def backward_block():
        # phase gradient from phases and ratios: -ratio sin(phase) (d sums + 2 value d squares)
        t["bytes"] += s * r * (w["phase"] + 3 * 4 + w["dphase"])
        t["trans"] += (3 if remat else 1) * s * r  # sin, and with the checkpoint cos and exp again
        t["flops"] += 12 * s * r
        # dF = dphase.T @ C, fp32 out; then dtheta = sum_r -2 opparity dF
        gemm(s * r * m, w["backward"], s * r * w["dphase"], 0)
        move("bytes_C", s * m * w["C_back"])
        move("bytes_F", r * m * 4 + r * m * 4 * 2 + m * 4)

    blocks = kS * kR
    for _ in range(B):
        # target moments: data (N, n) @ A.T in fp64, mod, means and squares
        gemm(N * n * R, TARGET_BITS, N * n * 8 + R * n * 8, N * R * 8 * 2)
        for _ in range(blocks):
            forward_block()
            values()
            if remat:
                forward_block()
            backward_block()
    t["bytes"] += m * n * (8 + 4)  # G cast from fp64 once per step
    t["ops_per_byte"] = t["flops"] / t["bytes"]
    return t


def hlo(name: str, setting: str, precision: str) -> dict:
    """XLA's cost analysis of the compiled step (CPU, compile only), scans unrolled. LIB sets the parity path: dense
    products on 3df3413, gathered single-qubit signs on main."""
    import jax
    import jax.numpy as jnp

    S, R, m, n, N, B, _, _ = sizes(name, setting)
    jax.config.update("jax_default_matmul_precision", "highest" if precision == "fp32" else None)
    gens = batch2.generators(n, batch2.DATASETS[name][0])
    step, _, _ = batch2.make_step(name, "s-only" if precision == "fp32" else "guideline", [S] * B, [R] * B, gens, n)
    args = (jax.ShapeDtypeStruct((m,), jnp.float64), jax.ShapeDtypeStruct((N, n), jnp.float64),
            jax.ShapeDtypeStruct((2,), jnp.uint32))
    scan = jax.lax.scan
    jax.lax.scan = functools.partial(scan, unroll=True)
    try:
        cost = step.lower(*args).compile().cost_analysis()
    finally:
        jax.lax.scan = scan
    return dict(flops=cost["flops"], trans=cost.get("transcendentals", 0.0), bytes=cost["bytes accessed"])


def e(x: float) -> str:
    return f"{x:.3g}"


def main() -> None:
    print("| model | setting | S, R per bandwidth | chunks (S, R) | format | ops/step | trans/step | bytes/step | "
          "ops/byte | BOPs/step | steps (pub, equal) | bytes/run pub | BOPs/run pub | bytes/run equal | BOPs/run equal |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = {}
    for name in MODELS:
        for setting in ("published", "guideline"):
            S, R, *_, sc, rc = sizes(name, setting)
            published, equal = steps(name, setting)
            for fmt in FORMATS:
                t = analytic(name, setting, FORMATS[fmt])
                rows[name, setting, fmt] = t | dict(run=equal)
                print(f"| {name} | {setting} | {S}, {R} | {sc}, {rc} | {fmt} | {e(t['flops'])} | {e(t['trans'])} | "
                      f"{e(t['bytes'])} | {t['ops_per_byte']:.1f} | {e(t['bops'])} | {published}, {equal} | "
                      f"{e(t['bytes'] * published)} | {e(t['bops'] * published)} | {e(t['bytes'] * equal)} | "
                      f"{e(t['bops'] * equal)} |")
    print("\nGuideline / published, same format (per step, which is also per run at the published steps; per run at "
          "the equal-compute steps)")
    print("| model | format | ops step | bytes step | BOPs step | ops run | bytes run | BOPs run |")
    print("|---|---|---|---|---|---|---|---|")
    for name in MODELS:
        for fmt in FORMATS:
            g, p = rows[name, "guideline", fmt], rows[name, "published", fmt]
            r = [g[k] / p[k] for k in ("flops", "bytes", "bops")]
            q = [g[k] * g["run"] / (p[k] * p["run"]) for k in ("flops", "bytes", "bops")]
            print(f"| {name} | {fmt} | " + " | ".join(f"{x:.2f}" for x in r + q) + " |")
    print("\nGPU: guideline mixed / published fp32, measured against the model (mixed as run on the GPU)")
    print("| model | measured | bytes | ops | BOPs | GB/s implied pub, guide | TF/s implied pub, guide | "
          "C, G share of guideline bytes |")
    print("|---|---|---|---|---|---|---|---|")
    for name in MODELS:
        p, g = rows[name, "published", "fp32"], rows[name, "guideline", "mixed-as-run"]
        tp, tg = MEASURED[name]
        print(f"| {name} | {tg / tp:.2f} | {g['bytes'] / p['bytes']:.2f} | {g['flops'] / p['flops']:.2f} | "
              f"{g['bops'] / p['bops']:.2f} | {p['bytes'] / tp / 1e9:.0f}, {g['bytes'] / tg / 1e9:.0f} | "
              f"{p['flops'] / tp / 1e12:.1f}, {g['flops'] / tg / 1e12:.1f} | "
              f"{g['bytes_C'] / g['bytes']:.2f}, {g['bytes_G'] / g['bytes']:.2f} |")
    print("\nShare of the sample-parity GEMM (Z @ G.T) in the operations, fp32")
    print("| model | published | guideline |")
    print("|---|---|---|")
    for name in MODELS:
        p, g = rows[name, "published", "fp32"], rows[name, "guideline", "fp32"]
        print(f"| {name} | {p['flops_parity'] / p['flops']:.2f} | {g['flops_parity'] / g['flops']:.2f} |")
    print("\nBit packing (Z, G and C at 1 bit, parity buffers dropped; F, phases and gradients unchanged)")
    print("| model | setting | format | bytes | packed | ratio |")
    print("|---|---|---|---|---|---|")
    for name in MODELS:
        for setting in ("published", "guideline"):
            for fmt in ("bf16", "mixed"):
                t = rows[name, setting, fmt]
                packed = packed_bytes(name, setting, fmt)
                print(f"| {name} | {setting} | {fmt} | {e(t['bytes'])} | {e(packed)} | {t['bytes'] / packed:.2f} |")
    if "--hlo" in sys.argv:
        print("\nCompile-only XLA cost analysis (CPU, scans unrolled) / analytic")
        print("| model | setting | precision | HLO flops | HLO trans | HLO bytes | flops ratio | bytes ratio |")
        print("|---|---|---|---|---|---|---|---|")
        for name in MODELS:
            for setting, precision in (("published", "fp32"), ("guideline", "fp32"), ("guideline", "mixed")):
                h = hlo(name, setting, precision)
                a = rows[name, setting, "fp32"]
                label = precision if precision == "fp32" else "mixed (emulated)"
                print(f"| {name} | {setting} | {label} | {e(h['flops'])} | {e(h['trans'])} | {e(h['bytes'])} | "
                      f"{h['flops'] / a['flops']:.3f} | {h['bytes'] / a['bytes']:.3f} |", flush=True)


def packed_bytes(name: str, setting: str, fmt: str) -> float:
    """Bytes with the 0/1 and +-1 arrays (Z, G, C and C_back) at 1/8 byte. F keeps its format: it carries theta, and
    one operand of the phase product must. The fp32 parity buffers of C and F vanish (the parity of a weight-<=2
    generator is the XOR of two bits), so they are dropped too."""
    t = analytic(name, setting, FORMATS[fmt] | dict(Z=1 / 8, G=1 / 8, C=1 / 8, C_back=1 / 8))
    S, R, m, _, _, B, sc, rc = sizes(name, setting)
    s, r = sc or S, rc or R
    blocks = (-(-S // s)) * (-(-R // r))
    passes = 2 if (sc or rc) else 1
    return t["bytes"] - B * blocks * passes * (s * m + r * m) * 4 * 2


# Library main's gathered parities (fast-parities a27cf06): C as the product of each generator's W support spins, F as
# a uint8 XOR of mask rows. Widths as FORMATS (C, F: the weighted flips -2 F theta as the product reads them); the
# library writes the weighted flips in fp32 and the product casts them, and on the GPU main multiplies the NVFP4
# gradient in bf16 (_nvfp4_bf16_product), so its as-run row has a 16 x 16 backward.
GATHER_FORMATS = {fmt: FORMATS[fmt] for fmt in ("fp32", "bf16", "mixed")} | {
    "mixed-as-run": FORMATS["mixed"] | dict(dphase=2, backward=(16, 16))}
W = 2  # support width of the weight-<=2 generators


def analytic_gather(name: str, setting: str, w: dict, *, counts=None) -> dict:
    """Per-step totals of main's step. The flips are built once per observable block, outside the sample scan; the
    checkpoint saves the phases (save_only_these_names("phases")), so its recomputation rebuilds C and the ratios but
    not the forward product or the weighted flips."""
    S, R, m, n, N, B, s_chunk, r_chunk = sizes(name, setting)
    s = s_chunk or S
    kS = -(-S // s)
    if counts is None:
        counts = [R] * B
    p = 2 if s_chunk is not None else 1
    t = dict(flops=0.0, trans=0.0, bytes=0.0, bops=0.0, bytes_C=0.0)

    def gemm(macs, bits, nbytes):
        t["flops"] += 2 * macs
        t["bops"] += macs * bits[0] * bits[1]
        t["bytes"] += nbytes

    def characters():  # spins from the fp64 samples, W gathers of the padded spins, their product
        t["flops"] += (W - 1) * s * m + 2 * s * n
        t["bytes"] += s * n * (8 + w["C"]) + 4 * W * m
        t["bytes_C"] += s * m * w["C"]

    def ratios():
        gemm(3 * s * r * n, RATIO_BITS, 3 * s * n * 4 + r * n * 4 + 3 * s * r * 4)
        t["trans"] += s * n

    for R in counts:
        r = batch2.chunk(R, m) or R
        kR = -(-R // r)
        gemm(N * n * R, TARGET_BITS, N * n * 8 + R * n * 8 + N * R * 8 * 2)
        for _ in range(kR):
            t["flops"] += (W - 1) * r * m  # flips: XOR of W gathered mask rows, uint8
            t["bytes"] += W * r * m + r * m + 4 * W * m
            for _ in range(kS):
                characters()
                t["flops"] += 3 * r * m  # weighted flips -2 F theta
                t["bytes"] += r * m * (1 + w["F"]) + 8 * m
                gemm(s * r * m, w["forward"], r * m * w["F"] + s * r * w["phase"])
                t["bytes_C"] += s * m * w["C"]
                ratios()
                t["bytes"] += s * r * (w["phase"] + 12)  # values
                t["trans"] += 2 * s * r
                t["flops"] += 10 * s * r
                if p == 2:
                    characters()
                    ratios()
                t["bytes"] += s * r * (w["phase"] + 12 + w["dphase"])  # phase gradient
                t["trans"] += (3 if p == 2 else 1) * s * r
                t["flops"] += 12 * s * r
                gemm(s * r * m, w["backward"], s * r * w["dphase"] + r * m * 4)
                t["bytes_C"] += s * m * w["C_back"]
                t["flops"] += 3 * r * m  # dtheta = sum_r -2 F dF
                t["bytes"] += r * m * (1 + 4) + 4 * m
    t["bytes"] += t["bytes_C"]
    t["ops_per_byte"] = t["flops"] / t["bytes"]
    return t


def gather_main() -> None:
    cases = [("published", "fp32")] + [("guideline", fmt) for fmt in GATHER_FORMATS]
    print("| model | setting | format | ops/step | trans/step | bytes/step | ops/byte | BOPs/step | C share of bytes | "
          "bytes/step dense | BOPs/step dense |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    rows = {}
    for name in MODELS:
        for setting, fmt in cases:
            t = rows[name, setting, fmt] = analytic_gather(name, setting, GATHER_FORMATS[fmt])
            d = analytic(name, setting, FORMATS[fmt])
            print(f"| {name} | {setting} | {fmt} | {e(t['flops'])} | {e(t['trans'])} | {e(t['bytes'])} | "
                  f"{t['ops_per_byte']:.0f} | {e(t['bops'])} | {t['bytes_C'] / t['bytes']:.2f} | {e(d['bytes'])} | "
                  f"{e(d['bops'])} |")
    print("\nGuideline / published fp32, gathered parities (per step; per run at the equal-compute steps)")
    print("| model | format | ops step | bytes step | BOPs step | ops run | bytes run | BOPs run |")
    print("|---|---|---|---|---|---|---|---|")
    for name in MODELS:
        p = rows[name, "published", "fp32"]
        published, equal = steps(name, "guideline")
        for fmt in GATHER_FORMATS:
            g = rows[name, "guideline", fmt]
            r = [g[k] / p[k] for k in ("flops", "bytes", "bops")]
            print(f"| {name} | {fmt} | " + " | ".join(f"{x:.2f}" for x in r + [x * equal / published for x in r])
                  + " |")
    if "--hlo" in sys.argv:
        print("\nCompile-only XLA cost analysis of main's step (CPU, scans unrolled) / analytic fp32")
        print("| model | setting | precision | HLO flops | HLO trans | HLO bytes | flops ratio | trans ratio | "
              "bytes ratio |")
        print("|---|---|---|---|---|---|---|---|---|")
        for name in MODELS:
            for setting, precision in (("published", "fp32"), ("guideline", "fp32"), ("guideline", "mixed")):
                h = hlo(name, setting, precision)
                a = rows[name, setting, "fp32"] if setting == "published" else analytic_gather(
                    name, setting, GATHER_FORMATS["fp32"])
                label = precision if precision == "fp32" else "mixed (emulated)"
                print(f"| {name} | {setting} | {label} | {e(h['flops'])} | {e(h['trans'])} | {e(h['bytes'])} | "
                      f"{h['flops'] / a['flops']:.3f} | {h['trans'] / a['trans']:.3f} | {h['bytes'] / a['bytes']:.3f} |",
                      flush=True)


if __name__ == "__main__":
    gather_main() if "--gather" in sys.argv else main()
