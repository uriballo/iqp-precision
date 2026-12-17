# Cost model of one training step: operations, bytes and bit operations

2026-12-06. Hardware-agnostic cost of the training step of `batch2.make_step` for the four large released models
(dwave, genomic-805, MNIST, scale_free), at the published counts (S = R = 1000 per bandwidth) and at the guideline
(S = N, R_b = 32 / 245 / 105 / 40), in fp32, bf16 and the mixed recipe. Script: `cost_model.py` (analytic tables;
`--hlo` adds XLA's compile-only cost analysis on CPU). Library: guideline-s-n-r-c at 3df3413 (the `guideline-rename`
worktree at 985c977 differs from it only in docstrings). No training and no GPU runs.

## Data flow of one step

Per bandwidth b (B = 3), `mmd` draws R masks A (R × n) and S reference samples Z (S × n), computes the target moments
once, and evaluates the masks in blocks of r = `observable_chunk` rows (outer) and the samples in blocks of
s = `sample_chunk` rows (inner). Every block, `_phase_differences` rebuilds both products from scratch:

| kernel | product / operation | reads | writes |
|---|---|---|---|
| sample parities | Z_blk (s × n) @ Gᵀ, then C = 1 − 2 mod(·, 2) | Z_blk, G (m × n) | parities (s × m, fp32), then C (s × m) |
| flip parities | A_blk (r × n) @ Gᵀ, then F = −2 mod(·, 2) θ | A_blk, G, θ | parities (r × m, fp32), then F (r × m) |
| phases | Φ = C @ Fᵀ | C, F | Φ (s × r) |
| ratios | (3, s, n) features @ Aᵀ, fp32 at HIGHEST | features, A | 3 arrays (s × r, fp32) |
| values | ratio · cos Φ, per-mask sum and sum of squares | Φ, ratios | 2r |
| phase gradient | −ratio · sin Φ · (dsum + 2 value dsquare) | Φ, ratios | dΦ (s × r) |
| backward product | dF = dΦᵀ @ C | dΦ, C | dF (r × m, fp32) |
| parameter gradient | dθ = Σ_r −2 parity · dF | dF, flip parities | m |

C is not kept between blocks: it is regenerated from Z on the fly in every block, as the flips are. When a block
covers all rows (every published case), there is no scan and autodiff keeps the forward's residuals (C, Φ, the
ratios), so each kernel runs once (p = 1). When the samples are chunked (every guideline case), `_chunked_sum` wraps
the block in `jax.checkpoint`: the forward runs once for the value and again inside the backward (p = 2), and the last
block is padded to a whole chunk (S' = k_S s rows). Chunks as run (`batch2.chunk`, 2²⁹ elements per block, MNIST
2³⁰): published none; guideline s = 4096 / 1024 / 2048 / 1024, r none. G (m × n, fp64) is cast to the GEMM format once
per step. The target moments read the data (N × n, fp64) once per bandwidth.

## Formulas

Per bandwidth, K = k_S k_R blocks, p = 1 (unchunked) or 2 (checkpointed); b_x is bytes per element of array x.

Operations (2 per multiply-add):

    ops = K [ p (2snm + 2rnm + 2srm + 6srn + 3sm + 3rm) + 2srm + 22sr ] + 2NnR

The four products are the sample parities (2snm), the flip parities (2rnm), the forward phase product (2srm, run p
times) and the backward product (2srm). Transcendentals: K [ p sn + (2 + (p = 2 ? 3 : 1)) sr ] (the log of the
per-qubit amplitudes; cos and exp; sin, and with the checkpoint cos and exp again).

Bytes moved, every kernel reading its inputs from memory and writing its outputs (no fusion across products):

    bytes = K [ p ( 2mn b_G + sm (8 + 2 b_C) + rm (8 + 2 b_F) + (s + r) n b_Z + sr (b_Φ + 12) + 12sn + 4rn + 8m )
                + sr (2 b_Φ + 24 + 2 b_dΦ) + sm b_C' + 12rm + 4m ] + 8Nn + 8Rn + 16NR,

plus 12mn per step for the cast of G. The sm (8 + 2 b_C) term is the fp32 parity buffer written and read, then C
written and read by the forward product. C' is C as the backward product reads it. At the guideline (S ≫ R, n > R)
the leading terms are p·sm(8 + 2b_C) + sm b_C' (C, 56-92 % of the bytes) and p·2mn b_G (G re-read by both parity
products in every block, 6-34 %). Arithmetic intensity is ops / bytes.

Bit operations (BOPs), per multiply-add the product of the two operand widths (Baskin et al. 2021, "UNIQ: Uniform
Noise Injection for Non-Uniform Quantization of Neural Networks", ACM TOCS; van Baalen et al. 2020, "Bayesian Bits:
Unifying Quantization and Pruning", NeurIPS):

    BOPs = K [ p ((snm + rnm) b²_par + srm b²_fwd + 3srn·32²) + srm b_bwd,A b_bwd,B ] + NnR·64²

The accumulator width is not counted (it is fp32 in every product of the three formats, fp64 for the target
parities). The ratio product is fp32 at HIGHEST and the target parities fp64 in every format, as the library computes
them; both are small.

## Formats

| format | parity products | forward phase product | backward product | b_C, b_F, b_Φ | b_dΦ | C as the backward reads it |
|---|---|---|---|---|---|---|
| fp32 | 32 × 32 | 32 × 32 | 32 × 32 | 4 | 4 | 4 |
| bf16 | 16 × 16 | 16 × 16 | 16 × 16 | 2 | 2 | 2 |
| mixed | 16 × 16 | 16 × 16 | 4 × 4 | 2 | 0.5625 | 2 |
| mixed-as-run | 32 × 32 | 16 × 16 | 32 × 32 | 2 | 4 | 4 |

The parity products have 0/1 inputs and integer sums up to n, exact in bf16 inputs with an fp32 accumulator. Mixed:
bf16 forward, NVFP4 phase gradient (4 bits plus one fp8 scale per 16 samples, 0.5625 bytes per element), fp32
accumulation and statistics. The library's NVFP4 product (`_scaled_product`) casts C to fp4 with unit scales, so the
backward is 4 × 4 bits; C is read once from its bf16 copy (an fp4 copy would halve that read again). "mixed-as-run" is
the recipe as the library ran it on the GPU: the parity products in the fp32 dtype (TF32 under default precision),
and no fp4 product, so the backward multiplies the NVFP4-rounded gradient, held in fp32, by C in fp32. The ratio
arrays stay fp32 (12 bytes per sample and mask) in every format, as the library writes them.

## Cost per step and per run

Run totals at the published step budget and at the guideline's equal-compute budget (`batch2_long.budget`, COSINE=1,
EQUAL=1: until the cumulative S·R matches the published one; for the published setting both are the published steps).

| model | setting | S, R per bandwidth | chunks (S, R) | format | ops/step | trans/step | bytes/step | ops/byte | BOPs/step | steps (pub, equal) | bytes/run pub | BOPs/run pub | bytes/run equal | BOPs/run equal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dwave | published | 1000, 1000 | None, None | fp32 | 2.13e+12 | 1.05e+07 | 1.98e+10 | 107.8 | 1.13e+15 | 2500, 2500 | 4.94e+13 | 2.84e+18 | 4.94e+13 | 2.84e+18 |
| dwave | published | 1000, 1000 | None, None | bf16 | 2.13e+12 | 1.05e+07 | 1.55e+10 | 137.2 | 3.31e+14 | 2500, 2500 | 3.88e+13 | 8.29e+17 | 3.88e+13 | 8.29e+17 |
| dwave | published | 1000, 1000 | None, None | mixed | 2.13e+12 | 1.05e+07 | 1.55e+10 | 137.3 | 2.47e+14 | 2500, 2500 | 3.88e+13 | 6.17e+17 | 3.88e+13 | 6.17e+17 |
| dwave | published | 1000, 1000 | None, None | mixed-as-run | 2.13e+12 | 1.05e+07 | 1.69e+10 | 125.8 | 8.64e+14 | 2500, 2500 | 4.23e+13 | 2.16e+18 | 4.23e+13 | 2.16e+18 |
| dwave | guideline | 10000, 32 | 4096, None | fp32 | 9.31e+12 | 4.16e+07 | 1.67e+11 | 55.8 | 4.75e+15 | 2500, 7813 | 4.17e+14 | 1.19e+19 | 1.3e+15 | 3.71e+19 |
| dwave | guideline | 10000, 32 | 4096, None | bf16 | 9.31e+12 | 4.16e+07 | 1.19e+11 | 78.1 | 1.19e+15 | 2500, 7813 | 2.98e+14 | 2.98e+18 | 9.31e+14 | 9.32e+18 |
| dwave | guideline | 10000, 32 | 4096, None | mixed | 9.31e+12 | 4.16e+07 | 1.19e+11 | 78.1 | 1.16e+15 | 2500, 7813 | 2.98e+14 | 2.9e+18 | 9.31e+14 | 9.06e+18 |
| dwave | guideline | 10000, 32 | 4096, None | mixed-as-run | 9.31e+12 | 4.16e+07 | 1.32e+11 | 70.5 | 4.54e+15 | 2500, 7813 | 3.3e+14 | 1.14e+19 | 1.03e+15 | 3.55e+19 |
| genomic-805 | published | 1000, 1000 | None, None | fp32 | 7.06e+12 | 1.14e+07 | 5.66e+10 | 124.8 | 3.64e+15 | 1000, 1000 | 5.66e+13 | 3.64e+18 | 5.66e+13 | 3.64e+18 |
| genomic-805 | published | 1000, 1000 | None, None | bf16 | 7.06e+12 | 1.14e+07 | 4.37e+10 | 161.7 | 9.4e+14 | 1000, 1000 | 4.37e+13 | 9.4e+17 | 4.37e+13 | 9.4e+17 |
| genomic-805 | published | 1000, 1000 | None, None | mixed | 7.06e+12 | 1.14e+07 | 4.37e+10 | 161.7 | 7.06e+14 | 1000, 1000 | 4.37e+13 | 7.06e+17 | 4.37e+13 | 7.06e+17 |
| genomic-805 | published | 1000, 1000 | None, None | mixed-as-run | 7.06e+12 | 1.14e+07 | 4.88e+10 | 144.8 | 2.89e+15 | 1000, 1000 | 4.88e+13 | 2.89e+18 | 4.88e+13 | 2.89e+18 |
| genomic-805 | guideline | 3338, 245 | 1024, None | fp32 | 2.18e+13 | 3.48e+07 | 2.4e+11 | 91.1 | 1.12e+16 | 1000, 1223 | 2.4e+14 | 1.12e+19 | 2.93e+14 | 1.37e+19 |
| genomic-805 | guideline | 3338, 245 | 1024, None | bf16 | 2.18e+13 | 3.48e+07 | 1.67e+11 | 130.8 | 2.81e+15 | 1000, 1223 | 1.67e+14 | 2.81e+18 | 2.04e+14 | 3.44e+18 |
| genomic-805 | guideline | 3338, 245 | 1024, None | mixed | 2.18e+13 | 3.48e+07 | 1.67e+11 | 130.8 | 2.57e+15 | 1000, 1223 | 1.67e+14 | 2.57e+18 | 2.04e+14 | 3.15e+18 |
| genomic-805 | guideline | 3338, 245 | 1024, None | mixed-as-run | 2.18e+13 | 3.48e+07 | 2e+11 | 109.2 | 9.67e+15 | 1000, 1223 | 2e+14 | 9.67e+18 | 2.45e+14 | 1.18e+19 |
| MNIST | published | 1000, 1000 | None, None | fp32 | 6.84e+12 | 1.14e+07 | 5.66e+10 | 120.9 | 3.86e+15 | 3000, 3000 | 1.7e+14 | 1.16e+19 | 1.7e+14 | 1.16e+19 |
| MNIST | published | 1000, 1000 | None, None | bf16 | 6.84e+12 | 1.14e+07 | 4.44e+10 | 154.0 | 1.33e+15 | 3000, 3000 | 1.33e+14 | 4e+18 | 1.33e+14 | 4e+18 |
| MNIST | published | 1000, 1000 | None, None | mixed | 6.84e+12 | 1.14e+07 | 4.44e+10 | 154.1 | 1.11e+15 | 3000, 3000 | 1.33e+14 | 3.33e+18 | 1.33e+14 | 3.33e+18 |
| MNIST | published | 1000, 1000 | None, None | mixed-as-run | 6.84e+12 | 1.14e+07 | 4.92e+10 | 139.1 | 3.15e+15 | 3000, 3000 | 1.48e+14 | 9.46e+18 | 1.48e+14 | 9.46e+18 |
| MNIST | guideline | 50000, 105 | 2048, None | fp32 | 1.86e+14 | 3.21e+08 | 2.11e+12 | 88.3 | 9.52e+16 | 3000, 3000 | 6.32e+15 | 2.85e+20 | 6.32e+15 | 2.85e+20 |
| MNIST | guideline | 50000, 105 | 2048, None | bf16 | 1.86e+14 | 3.21e+08 | 1.47e+12 | 126.6 | 2.39e+16 | 3000, 3000 | 4.41e+15 | 7.17e+19 | 4.41e+15 | 7.17e+19 |
| MNIST | guideline | 50000, 105 | 2048, None | mixed | 1.86e+14 | 3.21e+08 | 1.47e+12 | 126.6 | 2.27e+16 | 3000, 3000 | 4.41e+15 | 6.81e+19 | 4.41e+15 | 6.81e+19 |
| MNIST | guideline | 50000, 105 | 2048, None | mixed-as-run | 1.86e+14 | 3.21e+08 | 1.71e+12 | 108.8 | 8.75e+16 | 3000, 3000 | 5.13e+15 | 2.63e+20 | 5.13e+15 | 2.63e+20 |
| scale_free | published | 1000, 1000 | None, None | fp32 | 1.22e+13 | 1.2e+07 | 9.18e+10 | 132.4 | 6.41e+15 | 2000, 2000 | 1.84e+14 | 1.28e+19 | 1.84e+14 | 1.28e+19 |
| scale_free | published | 1000, 1000 | None, None | bf16 | 1.22e+13 | 1.2e+07 | 7.07e+10 | 171.9 | 1.79e+15 | 2000, 2000 | 1.41e+14 | 3.59e+18 | 1.41e+14 | 3.59e+18 |
| scale_free | published | 1000, 1000 | None, None | mixed | 1.22e+13 | 1.2e+07 | 7.07e+10 | 171.9 | 1.43e+15 | 2000, 2000 | 1.41e+14 | 2.86e+18 | 1.41e+14 | 2.86e+18 |
| scale_free | published | 1000, 1000 | None, None | mixed-as-run | 1.22e+13 | 1.2e+07 | 7.98e+10 | 152.4 | 5.25e+15 | 2000, 2000 | 1.6e+14 | 1.05e+19 | 1.6e+14 | 1.05e+19 |
| scale_free | guideline | 20000, 40 | 1024, None | fp32 | 1.35e+14 | 1.35e+08 | 1.65e+12 | 82.1 | 6.92e+16 | 2000, 2500 | 3.3e+15 | 1.38e+20 | 4.12e+15 | 1.73e+20 |
| scale_free | guideline | 20000, 40 | 1024, None | bf16 | 1.35e+14 | 1.35e+08 | 1.09e+12 | 124.0 | 1.73e+16 | 2000, 2500 | 2.18e+15 | 3.47e+19 | 2.73e+15 | 4.33e+19 |
| scale_free | guideline | 20000, 40 | 1024, None | mixed | 1.35e+14 | 1.35e+08 | 1.09e+12 | 124.0 | 1.7e+16 | 2000, 2500 | 2.18e+15 | 3.41e+19 | 2.73e+15 | 4.26e+19 |
| scale_free | guideline | 20000, 40 | 1024, None | mixed-as-run | 1.35e+14 | 1.35e+08 | 1.39e+12 | 97.1 | 6.74e+16 | 2000, 2500 | 2.79e+15 | 1.35e+20 | 3.49e+15 | 1.68e+20 |

Guideline / published in the same format. Per step, which is also per run at the published steps; per run at the
equal-compute steps.

Guideline / published, same format (per step, which is also per run at the published steps; per run at the equal-compute steps)
| model | format | ops step | bytes step | BOPs step | ops run | bytes run | BOPs run |
|---|---|---|---|---|---|---|---|
| dwave | fp32 | 4.37 | 8.45 | 4.19 | 13.65 | 26.40 | 13.10 |
| dwave | bf16 | 4.37 | 7.68 | 3.60 | 13.65 | 24.00 | 11.24 |
| dwave | mixed | 4.37 | 7.68 | 4.69 | 13.65 | 24.01 | 14.67 |
| dwave | mixed-as-run | 4.37 | 7.80 | 5.26 | 13.65 | 24.38 | 16.43 |
| genomic-805 | fp32 | 3.09 | 4.23 | 3.07 | 3.78 | 5.18 | 3.75 |
| genomic-805 | bf16 | 3.09 | 3.82 | 2.99 | 3.78 | 4.67 | 3.66 |
| genomic-805 | mixed | 3.09 | 3.82 | 3.65 | 3.78 | 4.67 | 4.46 |
| genomic-805 | mixed-as-run | 3.09 | 4.10 | 3.34 | 3.78 | 5.01 | 4.09 |
| MNIST | fp32 | 27.19 | 37.24 | 24.64 | 27.19 | 37.24 | 24.64 |
| MNIST | bf16 | 27.19 | 33.09 | 17.93 | 27.19 | 33.09 | 17.93 |
| MNIST | mixed | 27.19 | 33.09 | 20.43 | 27.19 | 33.09 | 20.43 |
| MNIST | mixed-as-run | 27.19 | 34.76 | 27.76 | 27.19 | 34.76 | 27.76 |
| scale_free | fp32 | 11.14 | 17.97 | 10.81 | 13.92 | 22.46 | 13.51 |
| scale_free | bf16 | 11.14 | 15.44 | 9.67 | 13.92 | 19.29 | 12.08 |
| scale_free | mixed | 11.14 | 15.44 | 11.89 | 13.92 | 19.30 | 14.87 |
| scale_free | mixed-as-run | 11.14 | 17.47 | 12.82 | 13.92 | 21.84 | 16.03 |


The sample-parity product carries most of the guideline's operations (share in fp32):

| model | published | guideline |
|---|---|---|
| dwave | 0.16 | 0.90 |
| genomic-805 | 0.22 | 0.59 |
| MNIST | 0.21 | 0.80 |
| scale_free | 0.25 | 0.91 |


So at S ≫ R the step is not dominated by the S × R work. It is dominated by building C: 2snm operations per block
and pass, against 2srm for each phase product, a factor n / R larger (15 for dwave, 3.3 genomic-805, 7.5 MNIST, 25
scale_free). The NVFP4 backward therefore changes little: its product is one of four, and dΦ is an S × R array, small
next to C. Mixed and bf16 move the same bytes within 0.1 %, and mixed saves 2-9 % of the BOPs of bf16 at the guideline.

## Against measured GPU step times

Guideline mixed / published fp32, measured and modelled. The guideline side uses mixed-as-run, the recipe as run there.
Implied rates are the model's bytes and operations divided by the measured median step time.

| model | measured | bytes | ops | BOPs | GB/s implied pub, guide | TF/s implied pub, guide | C, G share of guideline bytes |
|---|---|---|---|---|---|---|---|
| dwave | 2.87 | 6.68 | 4.37 | 4.00 | 198, 460 | 21.3, 32.4 | 0.92, 0.06 |
| genomic-805 | 1.87 | 3.53 | 3.09 | 2.66 | 218, 412 | 27.2, 45.0 | 0.56, 0.25 |
| MNIST | 8.87 | 30.21 | 27.19 | 22.67 | 130, 444 | 15.8, 48.3 | 0.77, 0.17 |
| scale_free | 1.62 | 15.18 | 11.14 | 10.52 | 48, 445 | 6.3, 43.3 | 0.62, 0.34 |


The bytes model explains the guideline times but not the ratios. The four guideline steps all imply 412-460 GB/s, about
half of the GPU's 864 GB/s, so their times are proportional to modelled bytes within ±6 %; their implied operation
rates spread by 1.5× (32-48 TF/s). The published fp32 steps are not memory-bound: they imply only 48-218 GB/s and run
at 6-27 TF/s, the throughput of fp32 products at HIGHEST (29 TF/s measured for the bare product). The measured ratios
are therefore 1.9-9.4× below the bytes ratios: the denominator is limited by fp32 arithmetic, the numerator by memory.
A two-regime account (guideline: bytes at 440 GB/s; published: operations at 24 TF/s, the dwave and genomic-805 mean)
gives the guideline times within 6 % and the dwave and genomic-805 published times within 12 %, so ratios of 3.4 and
1.55 against 2.87 and 1.87 measured. MNIST and scale_free published run 1.5× and 3.8× slower than that rate, which
neither count explains; time_steps.csv records whether that case was retried at a smaller block (then chunked and checkpointed, p = 2).

## Bit packing

Z, G and C are 0/1 or ±1, one bit in principle. F cannot be packed as the code builds it: it carries θ, and one
operand of the phase product must. With weight-≤2 generators the parity of z with generator {i, j} is z_i XOR z_j, so
the fp32 parity buffers and the K = n parity products disappear entirely. Bytes per step with Z, G and C at one bit,
the parity buffers dropped, and F, phases, gradients unchanged:

| model | setting | format | bytes | packed | ratio |
|---|---|---|---|---|---|
| dwave | published | bf16 | 1.55e+10 | 7.26e+09 | 2.14 |
| dwave | published | mixed | 1.55e+10 | 7.26e+09 | 2.14 |
| dwave | guideline | bf16 | 1.19e+11 | 4.98e+09 | 23.96 |
| dwave | guideline | mixed | 1.19e+11 | 4.97e+09 | 23.98 |
| genomic-805 | published | bf16 | 4.37e+10 | 1.97e+10 | 2.22 |
| genomic-805 | published | mixed | 4.37e+10 | 1.97e+10 | 2.22 |
| genomic-805 | guideline | bf16 | 1.67e+11 | 2.69e+10 | 6.20 |
| genomic-805 | guideline | mixed | 1.67e+11 | 2.69e+10 | 6.21 |
| MNIST | published | bf16 | 4.44e+10 | 2.17e+10 | 2.04 |
| MNIST | published | mixed | 4.44e+10 | 2.17e+10 | 2.04 |
| MNIST | guideline | bf16 | 1.47e+12 | 9.55e+10 | 15.38 |
| MNIST | guideline | mixed | 1.47e+12 | 9.55e+10 | 15.39 |
| scale_free | published | bf16 | 7.07e+10 | 3.26e+10 | 2.17 |
| scale_free | published | mixed | 7.07e+10 | 3.26e+10 | 2.17 |
| scale_free | guideline | bf16 | 1.09e+12 | 6.7e+10 | 16.29 |
| scale_free | guideline | mixed | 1.09e+12 | 6.7e+10 | 16.29 |


Packing cuts the guideline's bytes 6-24× and the published ones about 2×, after which the guideline costs fewer bytes
per step than packed published for dwave (5.0e9 against 7.3e9, bf16) and 1.4-4.4× more for the others. It needs a
phase product with a 1-bit operand and a real one (unpacked in the GEMM prologue, or a bit-serial kernel), which XLA
does not provide. Generating C as c_i c_j (c = 1 − 2z) instead of the K = n product would also remove 59-91 % of the
guideline's operations.

## Check against XLA's cost analysis

`jax.jit(...).lower(...).compile().cost_analysis()` of the real step, CPU, full size, compile only (abstract inputs,
under 1.5 GiB of RAM and 8 s per case). XLA counts a while-loop body once, so the check unrolls every scan
(`jax.lax.scan` with `unroll=True` while tracing; `jax.checkpoint`'s barriers keep the recomputation). Ratios are
HLO / analytic fp32. The mixed rows compile the recipe as emulated on the CPU (fp32 buffers with casts to bf16 and
fp4 behind optimization barriers), so their bytes are inflated against any native implementation.

| model | setting | precision | HLO flops | HLO trans | HLO bytes | flops ratio | bytes ratio |
|---|---|---|---|---|---|---|---|
| dwave | published | fp32 | 2.13e+12 | 1.05e+07 | 2.4e+10 | 1.002 | 1.217 |
| dwave | guideline | fp32 | 9.33e+12 | 4.16e+07 | 1.75e+11 | 1.003 | 1.046 |
| dwave | guideline | mixed (emulated) | 9.38e+12 | 4.4e+07 | 2.09e+11 | 1.008 | 1.254 |
| genomic-805 | published | fp32 | 7.08e+12 | 1.14e+07 | 6.53e+10 | 1.002 | 1.154 |
| genomic-805 | guideline | fp32 | 2.07e+13 | 3.49e+07 | 2.69e+11 | 0.950 | 1.122 |
| genomic-805 | guideline | mixed (emulated) | 2.08e+13 | 4.09e+07 | 3.02e+11 | 0.952 | 1.262 |
| MNIST | published | fp32 | 6.86e+12 | 1.14e+07 | 7.01e+10 | 1.002 | 1.239 |
| MNIST | guideline | fp32 | 1.83e+14 | 3.22e+08 | 2.34e+12 | 0.984 | 1.109 |
| MNIST | guideline | mixed (emulated) | 1.84e+14 | 3.54e+08 | 2.72e+12 | 0.987 | 1.291 |
| scale_free | published | fp32 | 1.22e+13 | 1.2e+07 | 1.07e+11 | 1.002 | 1.163 |
| scale_free | guideline | fp32 | 1.34e+14 | 1.36e+08 | 1.93e+12 | 0.986 | 1.170 |
| scale_free | guideline | mixed (emulated) | 1.34e+14 | 1.4e+08 | 2.18e+12 | 0.989 | 1.320 |

Operations agree within 0.3 % for the published steps and 1-5 % for the guideline (XLA merges the identical flip
products of the unrolled sample blocks, which the model counts per block). Transcendentals agree within 1 %. XLA's
bytes are 5-24 % above the model: the CPU program adds layout copies (the flips transposed to (m, R), for one), which
the model leaves out as layout-specific.

## Gathered parities (library main)

Library main (from 1efdb6b; branch fast-parities a27cf06) builds the parities without the products over n. The
paper's runs used 3df3413, which has only the dense path, so their scores stand and this section gives the adjusted
cost of the same step. The gather path is tested bit-identical to the dense one in fp32, bf16 and the mixed recipe.
`time_steps_gather.py --check` repeats that on a chunked tiny case (dwave columns, 12 qubits, S = 64 in chunks of 32,
R = 16): loss and gradient equal bit for bit in fp32 and the recipe. Main takes the path only when the generators are
concrete at trace time. `batch2.make_step` passes them as a jit argument, so `time_steps_gather.make_step` closes over
them instead.

Data flow on main (`estimator._sample_characters`, `_flip_parities`, `loss._mmd_from_entries`):

- **C:** spins 1 − 2z, padded with a +1 column, gathered once per support column and multiplied. That is
  (w − 1)·s·m multiplies, w = 2, written once as s × m in the character dtype (bf16 under the native recipe).
- **F:** a uint8 XOR of w gathered mask rows, generator-major (m × r). It is built once per observable block,
  outside the sample scan, and kept for the backward.
- **θ:** applied as −2·F·θ inside each sample block, written in the accumulate dtype (fp32) and cast by the product.
- **Checkpoint:** `jax.checkpoint(policy=save_only_these_names("phases"))`. The forward product runs once and its
  phases are saved. The recomputation in the backward rebuilds C (for dF = dΦᵀ C) and the ratios, but not the
  forward product or the weighted flips.
- **Backward on the GPU:** main multiplies the NVFP4 gradient in bf16 (`_nvfp4_bf16_product`). Its values are exact
  in bf16. So the as-run row is 16 × 16 bits, not 32 × 32.

Per bandwidth, with K = k_S k_R and p = 2 under the checkpoint (1 otherwise):

    ops   = K [ p ((w−1) sm + 2sn + 6srn) + 3rm + 2srm + 2srm + 3rm + 22sr ] + k_R (w−1) rm + 2NnR
    bytes = K [ p (sm b_C + sn (8 + b_C) + 4wm + 12sn + 4rn + 12sr) + rm (1 + b_F) + 8m + sm b_C + rm b_F
                + sr (3 b_Φ + 24 + 2 b_dΦ) + sm b_C' + 4rm + 5rm + 4m ] + k_R (w + 1 + 4w/r) rm + 8Nn + 8Rn + 16NR
    BOPs  = K [ srm b²_fwd + srm b_bwd,A b_bwd,B + p·3srn·32² ] + NnR·64²

There are no parity products left, so the BOPs are the two phase products (the gathers and XORs count as operations,
not as multiply-adds). Formats as above. The "mixed-as-run" row here has the 16 × 16 bf16 backward with dΦ held in bf16.

| model | setting | format | ops/step | trans/step | bytes/step | ops/byte | BOPs/step | C share of bytes | bytes/step dense | BOPs/step dense |
|---|---|---|---|---|---|---|---|---|---|---|
| dwave | published | fp32 | 1.45e+12 | 1.05e+07 | 1.24e+10 | 116 | 7.85e+14 | 0.34 | 1.98e+10 | 1.13e+15 |
| dwave | guideline | fp32 | 5.71e+11 | 4.16e+07 | 7.1e+10 | 8 | 2.89e+14 | 0.98 | 1.67e+11 | 4.75e+15 |
| dwave | guideline | bf16 | 5.71e+11 | 4.16e+07 | 3.61e+10 | 16 | 7.63e+13 | 0.96 | 1.19e+11 | 1.19e+15 |
| dwave | guideline | mixed | 5.71e+11 | 4.16e+07 | 3.61e+10 | 16 | 4.31e+13 | 0.96 | 1.19e+11 | 1.16e+15 |
| dwave | guideline | mixed-as-run | 5.71e+11 | 4.16e+07 | 3.61e+10 | 16 | 7.63e+13 | 0.96 | 1.32e+11 | 4.54e+15 |
| genomic-805 | published | fp32 | 3.93e+12 | 1.14e+07 | 3.26e+10 | 121 | 2.03e+15 | 0.36 | 5.66e+10 | 3.64e+15 |
| genomic-805 | guideline | fp32 | 3.95e+12 | 3.48e+07 | 8.26e+10 | 48 | 2.02e+15 | 0.77 | 2.4e+11 | 1.12e+16 |
| genomic-805 | guideline | bf16 | 3.95e+12 | 3.48e+07 | 4.68e+10 | 84 | 5.23e+14 | 0.68 | 1.67e+11 | 2.81e+15 |
| genomic-805 | guideline | mixed | 3.95e+12 | 3.48e+07 | 4.68e+10 | 84 | 2.89e+14 | 0.68 | 1.67e+11 | 2.57e+15 |
| genomic-805 | guideline | mixed-as-run | 3.95e+12 | 3.48e+07 | 4.68e+10 | 84 | 5.23e+14 | 0.68 | 2e+11 | 9.67e+15 |
| MNIST | published | fp32 | 3.95e+12 | 1.14e+07 | 3.41e+10 | 116 | 2.38e+15 | 0.33 | 5.66e+10 | 3.86e+15 |
| MNIST | guideline | fp32 | 2.01e+13 | 3.21e+08 | 8.09e+11 | 25 | 1.03e+16 | 0.93 | 2.11e+12 | 9.52e+16 |
| MNIST | guideline | bf16 | 2.01e+13 | 3.21e+08 | 4.2e+11 | 48 | 2.67e+15 | 0.90 | 1.47e+12 | 2.39e+16 |
| MNIST | guideline | mixed | 2.01e+13 | 3.21e+08 | 4.2e+11 | 48 | 1.48e+15 | 0.90 | 1.47e+12 | 2.27e+16 |
| MNIST | guideline | mixed-as-run | 2.01e+13 | 3.21e+08 | 4.2e+11 | 48 | 2.67e+15 | 0.90 | 1.71e+12 | 8.75e+16 |
| scale_free | published | fp32 | 6.16e+12 | 1.2e+07 | 5.13e+10 | 120 | 3.33e+15 | 0.35 | 9.18e+10 | 6.41e+15 |

Guideline / published fp32, both on the gathered path. Per step; per run at the equal-compute steps.

| scale_free | guideline | bf16 | 5.02e+12 | 1.35e+08 | 2.67e+11 | 19 | 6.55e+14 | 0.92 | 1.09e+12 | 1.73e+16 |
| scale_free | guideline | mixed | 5.02e+12 | 1.35e+08 | 2.67e+11 | 19 | 3.59e+14 | 0.92 | 1.09e+12 | 1.7e+16 |
| scale_free | guideline | mixed-as-run | 5.02e+12 | 1.35e+08 | 2.67e+11 | 19 | 6.55e+14 | 0.92 | 1.39e+12 | 6.74e+16 |

Guideline / published fp32, gathered parities (per step; per run at the equal-compute steps)
| model | format | ops step | bytes step | BOPs step | ops run | bytes run | BOPs run |
|---|---|---|---|---|---|---|---|
| dwave | fp32 | 0.39 | 5.70 | 0.37 | 1.23 | 17.82 | 1.15 |
| dwave | bf16 | 0.39 | 2.90 | 0.10 | 1.23 | 9.07 | 0.30 |
| dwave | mixed | 0.39 | 2.90 | 0.05 | 1.23 | 9.07 | 0.17 |
| dwave | mixed-as-run | 0.39 | 2.90 | 0.10 | 1.23 | 9.07 | 0.30 |
| genomic-805 | fp32 | 1.01 | 2.53 | 0.99 | 1.23 | 3.10 | 1.22 |
| genomic-805 | bf16 | 1.01 | 1.43 | 0.26 | 1.23 | 1.75 | 0.31 |
| genomic-805 | mixed | 1.01 | 1.43 | 0.14 | 1.23 | 1.75 | 0.17 |
| genomic-805 | mixed-as-run | 1.01 | 1.43 | 0.26 | 1.23 | 1.75 | 0.31 |
| MNIST | fp32 | 5.10 | 23.73 | 4.33 | 5.10 | 23.73 | 4.33 |
| MNIST | bf16 | 5.10 | 12.34 | 1.12 | 5.10 | 12.34 | 1.12 |
| MNIST | mixed | 5.10 | 12.34 | 0.62 | 5.10 | 12.34 | 0.62 |
| MNIST | mixed-as-run | 5.10 | 12.34 | 1.12 | 5.10 | 12.34 | 1.12 |
| scale_free | fp32 | 0.82 | 10.10 | 0.76 | 1.02 | 12.63 | 0.95 |
| scale_free | bf16 | 0.82 | 5.21 | 0.20 | 1.02 | 6.51 | 0.25 |
| scale_free | mixed | 0.82 | 5.21 | 0.11 | 1.02 | 6.51 | 0.13 |
| scale_free | mixed-as-run | 0.82 | 5.21 | 0.20 | 1.02 | 6.51 | 0.25 |

- **Operations per step:** on the gathered path the guideline needs fewer than published for dwave (0.39×) and
  scale_free (0.82×), and about as many for genomic-805 (1.01×). MNIST is the exception at 5.1×, because S·R per step
  there is 5.25× published.
- **Bytes:** C dominates the guideline's bytes (68-98 %), now as one bf16 write and two or three reads per block. In
  the recipe, guideline bytes are 1.4-12× published fp32.
- **Gather against dense:** the gather path cuts the guideline's bytes 3.3-4.1× in the recipe, and its BOPs 9-47×
  (dense BOPs were dominated by the parity products).
- **Compile-only check:** XLA's cost analysis of main's step (CPU, full size, scans unrolled, `--gather --hlo`)
  agrees on operations within 0.8 % in fp32 (1-7 % with the recipe emulated) and on transcendentals within 0.3 %.
  Bytes are 4-12 % above the model for the guideline and 44-48 % above for published. In the published program, XLA
  on CPU adds an fp32 copy of F for the parameter gradient and a transposed copy of dF, both R × m, which a GPU layout
  need not make.
