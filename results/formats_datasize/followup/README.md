# Forward precision on a 16-qubit teacher

The 60 runs in mantissa.txt compare six and seven fractional bits at fixed eight-bit exponent range with fp32. The five further fits test fp16 forward inputs, phases and cosines, bf16 amplitude ratios and NVFP4 phase gradients with fp32 accumulation and statistics. The runs use ROCm JAX 0.11.0. All five full mixed runs use the million-row training set.

The teacher and student share generators. The training sample uses data seed 16. Each fit starts near the teacher, uses Gaussian (mean weight 4), S = N and R rounded up from the rank in the corresponding rank JSON file. The JSON files preserve the original counts and training-row digests. The filename records the seed (0 through 4), mode and N (5000 if omitted). Adam uses 16,000 steps with cosine decay from 0.001. Each NPZ contains the unrounded parameters at each readout in kept, metrics in curve, and N, S, R and C. Load kept[-1] with numpy.load to recover the final parameters.

From the repository root, recompute the training objectives from saved parameters and the paired population statistics with

```sh
d=results/formats_datasize/followup
uv run --locked python -m experiments.precision_study.nsweep_score "$PWD/$d"
uv run --locked python -m analysis.decay_formats
```

Use the fp32 controls in this directory for these fits. The original bf16 combination and its controls reside in ../fits. The directories contain overlapping filenames. Score them separately.

For a training rerun set N, seed and mode from one row of mantissa.txt. For the full mixed runs use N=1000000 and mode=Pbase.fp16+ratios.bf16+phase_gradient.nvfp4. The following example repeats the first six-bit setting. The driver writes into experiments/precision_study/bench.

```sh
d=results/formats_datasize/followup
N=5000
seed=0
mode=Pgemm_inputs.e8m6
START=teacher COSINE=1 NROWS="$N" RANK_FILE="$d/rank$seed.json" PYTHONPATH="$PWD" XLA_FLAGS=--xla_allow_excess_precision=false uv run --locked python "$d/teacher.py" teacher 16 own 4 "$mode" "$seed"
```

At 50,000 and 200,000 rows, six-bit mean paired excess training loss reaches 2.89% and 10.25% of the reference loss. Seven bits give 3.87% at 200,000. At one million, the full fp16 combination gives a 1.64% median paired increase in population MMD squared and a 3.12% one-sided 95% upper bound on the geometric mean increase.
