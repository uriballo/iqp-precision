# Monte Carlo counts on spectral Born machines

## Question

Does the guideline carry over to discrete non-binary data? The guideline sets S = N latent samples and R = C characters
per step, with C the real-part constant C_re, and decays the learning rate to zero with a cosine. The test case is the
clock-model experiment of "Spectral Born machines" (arXiv:2607.06675, Sec. V A). We compare the guideline with their
counts, |K| = |Z| = 1000, and with their shape at the guideline's compute.

## Arms

The arms run on the degree-1 gate set (2592 parameters), then on degrees 2 (10 224) and 3 (22 896). Each arm runs 10^4
steps with Adam at 1e-3, for seeds 0 to 4.

| arm             | S (latents, their abs Z) | R (characters, their abs K) | learning rate        | summed S R |
|-----------------|--------------------------|-----------------------------|----------------------|------------|
| `theirs`        | 1000                     | 1000                        | constant             | 1.0e10     |
| `theirs-cos`    | 1000                     | 1000                        | cosine decay to zero | 1.0e10     |
| `guideline`     | N = 10 000               | ceil(C_re) = 1562           | cosine decay to zero | 1.56e11    |
| `theirs-cos-eq` | 3952                     | 3952                        | cosine decay to zero | 1.56e11    |
| `guideline-perturbed` | N = 10 000         | ceil(C_re) = 1562           | cosine decay to zero | 1.56e11    |
| `guideline`, `PRECISION=mixed` | N = 10 000 | ceil(C_re) = 1562         | cosine decay to zero | 1.56e11    |

`theirs-cos-eq` keeps their S = R but matches the guideline's S R per step, with S = R = round(sqrt(N ceil(C_re))).
It separates the effect of the counts from the effect of the compute. `guideline-perturbed` is the guideline in fp32
with the same keys and draws, its initial parameters scaled by 1 + 1e-6 N(0, 1). Its paired difference to the guideline
is the trajectory-divergence floor: a claim that the mixed guideline is within some margin of fp32 is judged against it.

## Settings

Training runs through PennyLane's `tcdq` (`pennylane2.labs.tcdq`, PennyLane main b51d11a), from the local copy
`tcdq_mixed/` (Apache-2.0, attribution and upstream commit in `tcdq_mixed/NOTE.md`). The copy is stock tcdq plus
`patch/tcdq-precision.diff` (74 lines added, 7 changed), an optional `precision` argument that only `PRECISION=mixed`
sets. Unset, it is bit-identical to stock tcdq in loss, gradient and four training steps (`check_mixed.py`). The driver
turns on float64 as importing pennylane2 does, so the numerics match stock tcdq's environment. Only the counts and
the schedule change between arms. S is tcdq's `n_samples` and R its `n_ops`, both plain arguments. The cosine decay is
an optax schedule passed as tcdq's `stepsize`. tcdq hands it to `optax.adam` unchanged, and a check with a constant
gradient gave steps of 1e-3, 8.5e-4, 5e-4 and 1.5e-4 over 4 steps, as intended. tcdq needed no changes and no
workarounds. Our own code is the C computation, the data generation and the driver.

- Model: tcdq's `build_qudit_expval_func`, 36 qudits of d = 16, with every one- and two-qudit gate whose powers are g in
  {15, 0, 1}.
- Loss: tcdq's `build_mmd_loss_hw`, the unbiased MMD^2 with the complete-graph heat kernel. t = 0.3191 sets the mean
  drawn weight to 3. Characters come from tcdq's law, identity included. Data moments are exact over all training rows.
- Optimizer: tcdq's Adam (jaxopt.OptaxSolver(optax.adam)) through `training_iterator`.
- Initialization: two-qudit parameters start at N(0, 0.001^2) and single-qudit parameters at zero.

Choices the paper leaves open, the same for all arms:

- **Uniform start.** The paper starts single-qudit parameters "such that the initial distribution is uniform". Degree-1
  single-qudit gates cannot produce a uniform law (one Fourier mode per site gives at best 0.03/d to 1.6/d per label).
  The driver passes a fixed phase pi z^2 / d per site through tcdq's `phase_fn` option, computed in integers as
  pi ((sum z^2) mod 32) / 16, so it lies in [0, 2 pi). This Zadoff-Chu sequence makes the output law exactly uniform
  (largest single-site moment 3e-8 in fp32), and its dummy parameter is not trained. Without it, the start at zero parameters is
  the point mass on the all-zero string. Accepted for every arm (2026-12-06).
- **Stopping.** `tcdq.train` stops early when the loss stalls (interval 100 by default). The paper reports 10^4
  iterations, so the driver uses `tcdq.training_iterator`, the same loop without the stopping rule.
- **Learning rate.** The paper says "initial learning rate 0.001", and tcdq's default is a constant step size. `theirs`
  is constant.
- **Precision.** The driver sets `jax_default_matmul_precision` to highest, so GPUs do not use TF32.
- **Mixed precision (`PRECISION=bf16`, GPU only).** The training step runs under
  `jax.default_matmul_precision("BF16_BF16_F32")`. In tcdq's step this reaches all 18 matrix products: the 2^w
  generator-by-latent products per gate weight, their backward transposes, and the data-moment product, which stays
  exact because its bf16 inputs (k/d and labels) are representable. Elementwise work stays fp32: cos/sin, phases,
  `phase_fn`, the complex exponential and the reductions. Evaluation stays at HIGHEST. XLA's CPU backend cannot run
  this algorithm, so it was checked on CPU through HLO and the error it raises, not through numbers. The first GPU run
  checks the numbers. The backward input cannot be quantized separately (NVFP4) without editing tcdq. The run uses the
  same seed and draws as the fp32 run, so `--compare` pairs them. Folder suffix `-bf16`.
- **Our recipe (`PRECISION=mixed`, any device).** batch2.RECIPE through `tcdq_mixed`'s `precision` argument, applied
  where iqp-cond applies it, with iqp-cond's own rounding functions. The rounding comes from v0.11.0 at commit aa77209,
  which the run environment pins and `mixed_recipe` asserts. Each run records the version in config.yaml. In tcdq, a gate
  block's phases are `theta @ B_0 - sum_sigma (C_sigma^T * theta) @ B_sigma`, where B holds the latent factors and C
  the character factors.
  - gemm_inputs bf16, gemm_accumulate fp32: both operands of every forward product are cast to bf16 behind an
    optimization barrier, and the product runs at HIGHEST. Unlike IQP's exact ±1 characters, B is not exact in bf16,
    as on bf16 hardware.
  - phases bf16: the summed phases are rounded with a straight-through gradient. The Zadoff-Chu start is included,
    like IQP's encoder offset. The rounding moves the start's single-site moments to at most 1e-3.
  - cosines bf16: the real and imaginary parts of `exp(i phases)` are rounded with the split rounder, as IQP's `_trig`
    does.
  - phase_gradient NVFP4: the R x S phase cotangent is quantized in blocks of 16 along the latents before the backward
    products (backward_accumulate fp32).
  - statistics fp32. ratios do not exist in tcdq.

  Two differences from IQP. First, the backward is emulated: only the cotangent is rounded to NVFP4, and the backward
  product's other operand, the latent factors, stays fp32. In IQP that operand is the exact ±1 characters, so there the
  emulation equals hardware. Second, parameters and Adam are fp32 in tcdq, whereas iqp-cond uses fp64. The products
  run in fp32, so this arm is slower than fp32, not faster. `--compare` pairs it with fp32 at the same arm, rate and
  seed. Folder suffix `-mixed`.

  `check_mixed.py` checks the recipe on CPU at degree 1, S = 10^4 = N and R = 256. At parameter scale 0.1 the full
  recipe's gradient has cosine 0.99986 and relative error 2.3% against fp32. The NVFP4 backward gives nearly all of
  that error, while the forward alone gives cosine 0.999997 and a loss difference of 7.6e-5. For scale, the fp32
  gradient at another Monte Carlo key differs by 133%. fp32 and mixed estimators in one process give the same bits
  before and after each other. Each hook alone matches iqp-cond's software rounding bit for bit on CPU, so a cast
  elided on a GPU fails the check. The script exits 1 on any failure. `PARAMS=<run folder>` runs checks 3 and 5 at a
  run's final parameters. The data moments stay fp32 (tcdq computes them once per step from the training rows, as
  iqp-cond's statistics are fp32).

  Before a pull request to tcdq, the diff needs cleanup:
  - The forward products run at HIGHEST, but the backward products use JAX's ambient matmul precision (the driver
    sets highest globally).
  - The docstrings use iqp-cond's terms (phases, cosines, phase gradient) without tcdq's notation.
  - `QuditPrecision` holds lambdas and is a static argument of `_group_phase_diffs`, so each new instance recompiles.
  - Tests are missing, including one for the `max_memory` path (here it agrees with the unblocked path to 5e-4).

## Scores

The physical scores come first.

- **Energy per site and sqrt(E|m|^2).** These are compared against the test rows (-1.614 and 0.864). The model cannot
  be sampled, but both quantities are linear in its moments. E[cos(2 pi (x_i - x_j) / d)] is the real part of the
  character e_i - e_j (k_i = 1, k_j = 15). Energy uses the 72 lattice bonds, and E|m|^2 = (36 + 2 sum_(i<j) cos) / 36^2
  uses all 630 pairs. tcdq estimates the 630 moments from 10 keyed calls of 10^4 latents, the same for every run, with a
  standard error over the calls. On the test rows these formulas reproduce the direct sample values exactly. E|m| itself
  is not linear in the moments, so the score is sqrt(E|m|^2) (test rows 0.864, against E|m| = 0.863).
- **Test MMD^2 at mean weights 1 to 6** (their Fig. 6). The training kernel is weight 3. Every run uses the same draws
  through tcdq's loss, 100 keyed calls of 1000 characters and 10^4 latents (`EVAL_KEY`). Each score has a standard error
  over the 100 calls.
- **Other MMD^2 scores.** Training-row MMD^2 at weight 3, and test MMD^2 at weight 3 every 1000 steps.
- **Uniform reference.** Each run scores its start, which is the uniform law, on the same draws (`test_mmd2_start`).

`--compare [DEGREE]` prints every score per arm (mean and standard deviation over seeds) and its difference to `theirs`.
Only `theirs-cos` is paired. It has the same counts and key chain as `theirs`, so at each seed it draws the same
characters and latents, and its difference is a paired mean +- standard error. The guideline and equal-compute arms
have other shapes, so they share only the initial parameters with `theirs`. Their differences are unpaired, the
difference of means +- the combined standard error. Mixed and bf16 runs are also paired with fp32 at the same arm,
rate and seed, and `guideline-perturbed` with `guideline`. `--compare` refuses to run when the loaded runs differ in
init, start phase (`start_phase`), tcdq copy (`tcdq_copy`, a hash of `tcdq_mixed/*.py`) or float64 (`x64`).

Why the physical scores lead: weight-3 test MMD^2 is bounded by what the uniform law scores. A numpy check with
2 x 10^5 characters gives 0.00154 +- 0.00006, and the paper's trained models reach about 0.0016. Almost all of the
weight-3 signal sits in weight-2 characters with zero net charge, about 1.6% of draws. The uniform start has energy per
site 0.00 and sqrt(E|m|^2) = 0.165 (1/6), far from the test rows' -1.614 and 0.864. The physical scores therefore
separate models where MMD^2 does not. The uniform law scores 0.00118 at weight 1 and 0.00167 at weight 2.

## Data

`data/clock_d16_L6_T0.7_{train,test}.npy` (10^4 rows each, uint8, 36 sites) come from `potts_data.py`. It runs
Metropolis on the 6 x 6 periodic clock model at J = 1, T = 0.7, with checkerboard sweeps and uniformly random
different-label proposals.

Every row is the final state of its own chain, so rows are independent and need no thinning. The burn-in is 2300 sweeps,
set by a hot/cold mixing check: block means agree from sweep 1200, and the global angle relaxes with an e-folding time of
444 sweeps. Energy and |m| have tau_int of 4 and 6 sweeps. The samples give energy per site -1.614 and |m| = 0.863,
which match the equilibrium means. See `data/NOTE.md`.

## C

The guideline sets R = ceil(C_re). C_re = 1572 on the training rows (5 draw seeds). The guideline arm uses the fixed
draw (`RANK_SEED` 0, `RANK_DRAWS` 4096, both in each config.yaml), which gives 1561.1, so R = 1562. The complex-Gram
constant is C = 3104.

The identity carries over exactly for the complex Gram matrix with |.|^2 in Var and Cov. The loss estimates only the
real part, Re K, and the constant for its Gram-matrix error is C_re. For binary data the characters are real and
C_re = C, so R = C_re is the paper's guideline unchanged. The derivation and an enumerated check are in
`DERIVATION.md`.

## Run

tcdq's `pennylane2` package pins jax 0.7.1, so it cannot share the repository's environment (jax 0.11.2).
It needs a separate venv: pennylane2 at b51d11a (for the comparison with stock tcdq),
`jax[cuda12]==0.7.1`, jaxopt, optax, tqdm, pyyaml and iqp-cond at aa77209 without dependencies. Without the CUDA extra, the same venv runs the smoke tests on CPU. From the repository root:

```sh
PYTHONPATH=. ENV/bin/python -m experiments.spectral.potts --estimate          # run list, summed S R, GPU hours
PYTHONPATH=. ENV/bin/python -m experiments.spectral.potts ARM SEED [DEGREE]   # one run
PYTHONPATH=. ENV/bin/python -m experiments.spectral.potts --evaluate experiments/spectral/runs/<run>   # reload, re-score
PYTHONPATH=. ENV/bin/python -m experiments.spectral.potts --compare [DEGREE] [LR]  # scores per arm and lr
python -m experiments.spectral.potts --rank                                   # C on the training rows (numpy only)
python -m experiments.spectral.identity_check                                 # the check in DERIVATION.md (numpy only)
PYTHONPATH=. ENV/bin/python -m experiments.spectral.check_mixed [DEGREE] [S] [R]  # tcdq_mixed and PRECISION=mixed
```

`LR` overrides the learning rate (default the paper's 1e-3). Any other value is recorded in config.yaml and adds
`-lr<LR>` to the run folder, so probe runs never take a 1e-3 folder. `--compare` groups by arm and learning rate,
and with an LR argument shows only that rate next to `theirs` at 1e-3. Each run writes
`runs/potts-deg<degree>-<arm>-seed<seed>[-lr<LR>]/` with `run.npz` (final parameters, training losses, test
curve), `config.yaml` and `NOTE.md`. Smoke tests set `STEPS`, `N_ROWS`, `EVAL_CHUNKS` and `EVAL_SAMPLES` and write to
`-smoke` folders. Every arm passed through tcdq with 3 steps, N_ROWS = 300 and 3 x 1000 evaluation characters with 200
latents. Degree 2 also ran. A reload reproduced the saved scores, and `--compare` printed the table.
