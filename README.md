# How much precision does classical IQP training need?

Scripts, run configurations and derived data for the paper of the same title by Oriol Balló-Gimbernat, Marcelo Sánchez
and Fernando Vilariño.

Classical IQP training estimates the MMD loss with S reference samples and R Pauli-Z observables per step.
The data-driven guideline sets S to the training size and R from the observable sampling rank of the kernel,
then decays the step size to zero. The paper recommends fp16 forward inputs and NVFP4 backward inputs with fp32 accumulation.
Across 235 seeds in 37 settings, this combination passed the 5% test against fp32 in 33 settings.
Four settings were unresolved and none failed. The separate bf16 forward and NVFP4 backward comparison
covered 395 seeds in 49 settings, with 43 passes and six unresolved results.

## Reproduce the paper

The commands below use the included scores, learning curves and parameter snapshots. They run on CPU without
raw genomic data or access to the authors' working directories. Training from scratch is separate.
The paper uses **statistical resolution** for the expected squared MMD between a finite sample and its source
and **reference loss** for the population loss of a model fitted exactly to the training sample.

## Setup

Python 3.13 and [uv](https://docs.astral.sh/uv/):

```sh
uv sync --locked
```

`pyproject.toml` pins the library [iqp-cond](https://github.com/uriballo/iqp-cond) at commit a27cf06 of its public
main branch, and JAX at 0.11.2. The runs used the library states named in each run plan. The figure and analysis scripts
use the locked Python environment. `experiments/published_recipes/build_datasets.py` also needs pandas,
scikit-learn and h5py, which the lock file leaves out.

## Figures and tables

Run from the repository root. The plotting script writes PDF and PNG files to `figures/out/`. The two diagrams
require pdfLaTeX with TikZ and standalone. Installing Latin Modern Sans gives the plots the manuscript fonts.

```sh
(cd figures/tikz && pdflatex -halt-on-error designS8b.tex && pdflatex -halt-on-error precision_overview.tex)
uv run --locked python figures/paper_figures.py
uv run --locked python figures/conditional_scaling.py
uv run --locked python -m analysis.condcw_scaling
uv run --locked python analysis/counts.py
uv run --locked python -m analysis.refresh
uv run --locked python -m experiments.precision_study.nsweep_score
uv run --locked python -m experiments.precision_study.nsweep_score "$PWD/results/formats_datasize/followup"
uv run --locked python -m analysis.decay_formats
uv run --locked python -m analysis.ranks
uv run --locked python -m analysis.proportional
uv run --locked python -m analysis.ising
uv run --locked python analysis/kurkin.py
uv run --locked python -m analysis.additional
```

The two TikZ diagrams compile in `figures/tikz/`. The Python scripts write the other seven figures
and additional diagnostics to `figures/out/`. The directory names in the archive predate the final figure numbering.

| Paper item | Output or analysis | Inputs |
| --- | --- | --- |
| Figs. 1–2 | `designS8b.pdf` (schematic) and `precision_overview.pdf` | [TikZ sources](figures/tikz/) |
| Fig. 3 | `sampling_rank.pdf` | Benchmark counts in `make_sampling_rank` in [paper_figures.py](figures/paper_figures.py) |
| Fig. 4 | `number_formats.pdf` | Format definitions in `make_number_formats` |
| Fig. 5 | `counts.pdf`, `analysis/counts.py` | `results/exact_reference/`, `results/cosine/fig3*/`, `results/observables/` |
| Fig. 6 | `formats_results.pdf`, `analysis/decay_formats.py` | `results/cosine/fig4*/`, `results/cosine/fig6_t/` |
| Fig. 7 | `time_to_loss.pdf` | [Native GPU timing measurements](results/gpu_time_to_loss/) |
| Fig. 8 | `conditional_scaling.pdf`, `analysis/condcw_scaling.py` | [Conditional Curie–Weiss runs](results/condcw_scaling_corrected/) |
| Fig. 9 | `equal_compute.pdf`, `analysis/counts.py` | `results/cosine/table3/` and `table3_followup/` |
| Appendix A.1 | `analysis/ranks.py` | [Sampling ranks and settings](runs/exact-denominator/README.md) |
| Appendix A.2 | `analysis/refresh.py` | [Observable refresh scores](results/observables/refresh/) |
| Appendix A.3 and Sec. V.D | `analysis/decay_formats.py`, `experiments/precision_study/nsweep_score.py` | [Cosine runs](results/cosine/) and [teacher sweeps](results/formats_datasize/) |
| Table I | `analysis/proportional.py`, `analysis/ising.py` | [Full-test scores and distance counts](results/released/README.md) |
| Table II | `analysis/kurkin.py`, `analysis/additional.py` | `results/spectral/clock_by_seed.csv`, `results/kurkin/`, `results/tolotti/` |

Figure 8 uses the corrected validation scores. The [checkpoint notes](experiments/condcw_scaling_recovered/README.md)
explain the phase correction and how to reproduce it from the saved parameters.
The original scores under `results/condcw_scaling/` are retained for provenance.

Figure 5 averages the three most recent readouts within a run at each checkpoint before computing
gaps. Figure 9 compares final readouts at the same total sample–observable budget.
Table I reports the mean ± sample standard deviation of percentage changes across four seeds.
Table II reports the mean ± sample standard deviation across five runs. The validation tests in
Appendix A.3 use one-sided 95% confidence bounds on the mean log ratio to the matching fp32 run.

## How the runs were made

The [cosine run notes](runs/exact-denominator/README.md) specify data seeds, sampling ranks,
training counts and format settings. For example, to retrain one 16-qubit Ising run for Fig. 5b:

```sh
RANK_FILE=runs/exact-denominator/ranks.json STEPS=16000 LR=0.01 COSINE=1 \
  uv run --locked python -m experiments.precision_study.bench ising 16 w2 4 C 0
```

The driver writes `experiments/precision_study/bench/<tag>.npz`. Its docstring lists the modes.
The exact-reference runs for Fig. 5a use [a separate driver](runs/counts_samples_decay_16_qubits.txt).
For the teacher sweep in Sec. V.D use `START=teacher`, `COSINE=1`, `NROWS` set to the training size and
`teacher 16 own 4` followed by the format mode and seed. The archived runs used a pre-release driver.
The original sweep contains 140 endpoints. The [mantissa and fp16 follow-up](results/formats_datasize/followup/README.md) contains 65 additional fits. Score each separately to keep the fp32 controls paired within each batch. The stored arm name `floor` denotes the reference loss.

See [released-model training](runs/released_proportional.md) for the corresponding datasets and GPU workflow.
For the spectral model, [the training instructions](experiments/spectral/README.md) specify the extra environment.
The clock CSV contains all five seeds per degree and arm at mean weight 3. The 20-qubit fits in `results/tolotti/`
contain the two sets of five parameter vectors, common initialization, training-data seed, kernel and allocation.
The comparison uses 400 samples and 3072 observables for 5120 steps at the stored learning rate. The guideline
uses 1000 samples and cosine decay over the last quarter. `analysis.additional` re-evaluates both sets exactly
and compares them with the saved scores. To retrain the guideline use
`uv run --locked python -m experiments.precision_study.tolotti hopfield` or replace `hopfield` with `hamming`.

## Data scope

The compact release keeps final parameters and curves for the cosine batch, per-seed estimates for the released
models, and aggregate distance counts for statistical resolution. Full GPU checkpoints, optimizer states and
the large external datasets remain outside the repository. The format and cost comparisons use the algorithms
and assumptions in the manuscript. Figure 7 uses measured wall-clock times. The separate bit-operation and memory-traffic estimates come from the cost model.
