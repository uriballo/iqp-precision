# Sampling ranks and cosine runs

The [manifest](../../results/cosine/manifest.csv) lists 2,700 completed runs, one per output. Files are relative
to `results/cosine/<panel>/`. Their NumPy archives contain the full readout curve, final parameter vector
(`kept[-1]`) and completion flag. The manifest supplies S, observable counts, steps, and the rank used at launch.
An entry of `all` means the analytical kernel. The four mixture settings have separate bandwidth counts joined
by a vertical bar. Their 120 runs replace the earlier allocations. Only the replacement results are included.

The fp64 panel pairs 35 full runs with the fp32 validation baselines. These cover the four unresolved
settings through 64 qubits. Use the mode shown in the manifest, including both fp64 accumulators,
with the same training rows, seed, rank file and mixture allocation as the corresponding P run.
These checks ran with ROCm JAX 0.11.0. The archive excludes short timing checks.

The fp16_t and fp16_g panels test fp16 forward inputs, bf16 amplitude ratios and NVFP4 backward inputs.
They use the corresponding fig6_t and fig6_g settings, seeds 0–4 and the same fp32 baselines.
The fp16L_t and fp16L_v panels repeat the recipe on the seven N = 50,000 settings with every seed of the bf16
arm (75 runs). The full validation includes 37 fp16 and 49 bf16 settings, each with NVFP4 backward inputs. Run `uv run --locked python -m analysis.decay_formats`
from the repository root to reproduce the upper bounds.

The curve columns are step, held-out MMD², training MMD² and covariance error, followed where available by the
exact population MMD² and TVD. For the chain and Curie–Weiss diagnostics see the readout in
`experiments/precision_study/bench.py`. Figure 5 uses a peak step size of 0.01.
At each checkpoint, average the three most recent readouts within each fit, then divide by the paired
reference mean and subtract one. Panel a uses the training objective and exact training. Panel b uses
population MMD² and the analytical kernel at S = N. Both panels pool absolute gaps across ten settings,
with four paired seeds per setting in a and five in b. Figure 9 compares final losses under a fixed budget.
The other cosine panels use 0.001.
The filenames encode dataset, qubits, generator set, kernel, mode and initialization seed. The data seed is the
number of qubits. Use `NROWS` for the training size (5000 unless the name contains an N suffix),
`STEPS` from the manifest, `COSINE=1`, and `INIT=data` for names containing `initdata`.

The input job rows enumerate the datasets and kernels for rank estimation. The launch manifest preserves the
original estimates. The final estimates are in `ranks.json`. Extending the four Ising chain estimates to
1024 draws left the integer allocations unchanged. Other large simulated datasets met the 1% threshold at 512.
For a training rerun set `RANK_FILE=runs/exact-denominator/ranks.json` from the repository root. The driver
checks the training rows against the saved digest. The joint rank for a mixture is split in proportion to each
bandwidth's nonidentity mass and rounded up separately.

To recompute ranks from raw data, first prepare the MNIST splits as in [the released-model notes](../released_proportional.md).
From this directory run `PYTHONPATH=../.. uv run --locked python ranks.py` to write ranks.json.
For the large released models `PYTHONPATH=../.. uv run --locked python released_precision.py` checks the first
set of draws in blocks of 512, then reports the relative standard error of C + 1 over five independent sets
of 2048 draws per bandwidth. The released ranks themselves come from `experiments.published_recipes.released_ranks`.

## Observable counts and step size

The C/4 and C/8 runs in Fig. 5 use the same five seeds, 16,000 steps, 5000 rows, S = 5000 and peak 0.01
as the other counts. Use modes Ck0.25 and Ck0.125 with COSINE=1 in the README command. These runs
used the locked CPU environment. The 16-qubit convolutional panel uses exact kernel weights
for every population score and for the analytical reference. The latter ran with ROCm JAX 0.11.0.

The matched schedule check in Appendix A uses results/observables/constant_matched and results/cosine/fig3.
For the constant arm use the same command with COSINE=0, modes C, Ck0.25 and Ck0.125, Ising or teacher,
w2, Gaussian mean weight 4 and seeds 0–4. Compare the three final population readouts as in Fig. 5b,
dividing the constant-step mean by the paired cosine mean. The additional constant-step sweep uses the
original sampled rank estimates. Run analysis/counts.py for both comparisons.
