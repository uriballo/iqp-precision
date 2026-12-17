# Calorimeter IQP Born machine against the guideline

`calorimeter.py` compares the five released models of Slim et al. (arXiv:2605.27735) with the same model trained by our guideline.

## Question

Slim et al. train a 64-qubit model with an enumerated weight-≤2 kernel (PSCK). Does our guideline match or beat their released models, on their metrics and on our test MMD², and at what compute per step?

## Model

Their model is a uniform mixture of 8 IQP circuits. All circuits share one gate set: 64 single-qubit gates and an Erdős–Rényi pair layer of average degree 6, with 256 to 287 gates per circuit. The pair layer's graph seed is seed + 1, so every seed has its own graph.

The library expresses the mixture exactly as one IQP circuit on 67 qubits. The last 3 qubits are marginalized ancillas, and the generators are g ∪ s for every gate g and every ancilla subset s. This is their own cIQP compilation. On shared samples the compiled estimator equals their mixture estimator to 1e-15. Adam updates their per-circuit angles θ (8 × |G|), and the compiled parameters are a linear map of θ inside the loss.

Two differences from their estimator. The ancilla bits of each sample pick its circuit, so the samples per circuit are random (S/8 on average), where they draw M per circuit. Our latents are iid, where theirs are antithetic.

## Arms

| | Released (theirs) | Guideline (ours) | fp64 (ours) |
|---|---|---|---|
| Kernel | heat diagonal over τ ∈ {0.1, …, 0.9} + 5·J*ᵀJ*, the 2080 observables of weight ≤ 2, all enumerated | Gaussian; its mask law has mean weight 2 (p = 2/64, σ = 2.7834), so drawn non-identity observables average 2/0.869 = 2.3 | as guideline |
| Samples per step | U-statistic, 2 batches × 8 circuits × 4096 antithetic latents | S = N = 38,146 | as guideline |
| Observables per step | 2080 | R = ⌈C⌉ = 446 | as guideline |
| Optimizer | Adam 0.02, gradient clip 10, cosine restarts every 100 steps with Adam reset | Adam 0.02, cosine decay to zero | as guideline |
| Parameters scored | best training-loss checkpoint | final | final |
| Precision | fp64 | `batch2.RECIPE` (bf16 products, fp32 accumulation, NVFP4 backward input) | fp64 |
| Start | N(0, 0.1) from `default_rng(seed + 1000 l)`, their graph | the same | the same |

The fp64 arm separates the effect of precision from that of the Monte Carlo counts. Seeds 42 to 46 in every arm; a seed gives the same graph and initialization in all three.

C for our kernel is 445.2. For their heat diagonal it is 1116.3, with the mask law proportional to the heat weights over their 2080 observables.

## Budgets

Declared before any scoring:

- Main: 1500 steps. This is their number of updates and their schedule horizon, at 1/8 of their sample-observable pairs.
- Secondary: 12,000 steps (`STEPS=12000`), equal sample-observable pairs.

The compute unit is the sample-observable pair. Theirs is 2·8·4096·2080 = 1.36e8 per step, ours S·R = 1.70e7, 8 times fewer. Per pair, their code touches only the observable's active gates and ours contracts over all 8|G| compiled generators, so wall time is not compared across codes.

## Scoring

The driver scores every model on the same latents. It reproduces their `scripts/run_evaluation.py` metrics:

- z MAE, ρ MAE and the Pearson r of ρ against the raw-data correlations, on train and test, at M = 10⁵ latents per circuit;
- per-feature W1 in levels, from the Walsh–Hadamard inversion of the 255 intra-feature moments (M = 5·10⁴);
- heat MMD² on test.

z MAE, ρ MAE, Pearson r and heat MMD² are functions of the 2080 weight-≤2 moments that their loss enumerates, so they favour their objective. W1 depends on the intra-feature moments of every weight, which neither loss targets directly, so it is the most neutral of their metrics. The ρ MAE has an encoding floor, the ρ MAE of the quantile levels themselves: 0.0515 on train and 0.0548 on test. `scores.csv` carries it beside every row.

The driver adds the unbiased test MMD² under our kernel: 2048 shared masks and two independent halves of 2¹⁴ latents per circuit. It is the mean over non-identity observables, so it leaves out the 0.869 non-identity mass and is not on the training-loss scale.

`--check` reproduces their `eval_metrics.json` for all five released models to every printed digit, because the latents are identical. The means match the paper's Table X: ρ MAE train 0.068 ± 0.006, test 0.070 ± 0.006, z MAE 0.0112, W1 from 2.0 to 24.9, and gap 0.0019. Each model takes about 25 s on a CPU.

## Data

The data are in `data/calorimeter/`, copied from jamalslim/ciqp-moiqp at commit 972b9d2 (MIT); `PROVENANCE.md` there lists them. The folder is git-ignored like the rest of `data/`.

## Run

From the repository root:

    PYTHONPATH=. python -m experiments.published_recipes.calorimeter --check       # released scores vs theirs
    PYTHONPATH=. python -m experiments.published_recipes.calorimeter --constants   # C, compute, step budgets
    PYTHONPATH=. python -m experiments.published_recipes.calorimeter 42            # guideline, 1500 steps
    PYTHONPATH=. python -m experiments.published_recipes.calorimeter 42 fp64       # fp64 arm, 1500 steps
    STEPS=12000 PYTHONPATH=. python -m experiments.published_recipes.calorimeter 42  # secondary budget
    PYTHONPATH=. python -m experiments.published_recipes.calorimeter --score       # scores.csv for every model

Smoke test: `STEPS=5 S=256 R=16 RUNS=/tmp/runs ...` takes seconds on CPU. Runs go to `calorimeter_runs/<arm>-seed<s>[-steps<t>][-s<S>][-r<R>]/`, every override in the name, so a smoke run cannot take a real run's folder. `config.yaml` records the library version and the repository commit.

## Cost

One step at S = 4096, R = 64 and at S = 8192, R = 64 took 0.014 s and 0.038 s on a CPU in the recipe. Scaled linearly in S·R to S = 38,146, R = 446, that is 0.9 to 1.2 s per step. A 1500-step run is then about 25 to 30 CPU-minutes, and a 12,000-step run 3 to 4 hours.

On one GPU, `batch2`'s flop model gives 0.012 s per step, mostly overhead: about 20 s per 1500-step run plus compilation, and under 1 GPU-hour for the recipe runs. The fp64 arm, about 6·S·R·m = 2.1e11 flops per step at the GPU's 1.2 TFLOP/s in fp64, takes about 0.2 s per step, roughly 5 minutes per 1500-step run. The model fits a CPU host as well.
