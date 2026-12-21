# Statistical and numerical precision for scaling classical IQP training on GPUs

Code, run configurations, and derived results for *Statistical and numerical precision for scaling classical IQP training on GPUs* by Oriol Balló-Gimbernat, Marcelo Sánchez, and Fernando Vilariño.

This repository reproduces all figures and tables in the paper from the included scores, learning curves, and parameter snapshots on CPU, and contains the training scripts used for the GPU experiments with [iqp-cond](https://github.com/uriballo/iqp-cond).

## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/):

```sh
uv sync --locked
```

Dataset preparation in `experiments/published_recipes/build_datasets.py` additionally requires `pandas`, `scikit-learn`, and `h5py`. Compiling the two TikZ diagrams requires `pdflatex` with `tikz` and `standalone`; installing Latin Modern Sans matches the manuscript plot fonts.

## Reproducing figures and tables

Run from the repository root. Python plotting scripts write PDF and PNG outputs to `figures/out/`, and the TikZ diagrams compile in `figures/tikz/`.

```sh
(cd figures/tikz && pdflatex -halt-on-error designS8b.tex && pdflatex -halt-on-error precision_overview.tex)
uv run --locked python -m figures.paper_figures
uv run --locked python -m figures.conditional_scaling
uv run --locked python -m analysis.condcw_scaling
uv run --locked python -m analysis.counts
uv run --locked python -m analysis.refresh
uv run --locked python -m experiments.precision_study.nsweep_score
uv run --locked python -m experiments.precision_study.nsweep_score "$PWD/results/formats_datasize/followup"
uv run --locked python -m analysis.decay_formats
uv run --locked python -m analysis.ranks
uv run --locked python -m analysis.proportional
uv run --locked python -m analysis.ising
uv run --locked python -m analysis.kurkin
uv run --locked python -m analysis.additional
```

| Paper item | Script / output | Inputs |
| --- | --- | --- |
| Figs. 1–2 | `designS8b.pdf`, `precision_overview.pdf` | [figures/tikz/](figures/tikz/) |
| Fig. 3 | `sampling_rank.pdf` | [figures/paper_figures.py](figures/paper_figures.py) |
| Fig. 4 | `number_formats.pdf` | [figures/paper_figures.py](figures/paper_figures.py) |
| Fig. 5 | `counts.pdf`, [analysis/counts.py](analysis/counts.py) | `results/exact_reference/`, `results/cosine/fig3*/`, `results/observables/` |
| Fig. 6 | `formats_results.pdf`, [analysis/decay_formats.py](analysis/decay_formats.py) | `results/cosine/fig4*/`, `results/cosine/fig6_t/` |
| Fig. 7 | `time_to_loss.pdf` | [results/gpu_time_to_loss/](results/gpu_time_to_loss/) |
| Fig. 8 | `conditional_scaling.pdf`, [analysis/condcw_scaling.py](analysis/condcw_scaling.py) | [results/condcw_scaling_corrected/](results/condcw_scaling_corrected/) |
| Fig. 9 | `equal_compute.pdf`, [analysis/counts.py](analysis/counts.py) | `results/cosine/table3/`, `results/cosine/table3_followup/` |
| Table I | [analysis/proportional.py](analysis/proportional.py), [analysis/ising.py](analysis/ising.py) | [results/released/](results/released/README.md) |
| Table II | [analysis/kurkin.py](analysis/kurkin.py), [analysis/additional.py](analysis/additional.py) | `results/spectral/clock_by_seed.csv`, `results/kurkin/`, `results/tolotti/` |
| Appendix A | [analysis/ranks.py](analysis/ranks.py), [analysis/refresh.py](analysis/refresh.py), [analysis/decay_formats.py](analysis/decay_formats.py) | [runs/exact-denominator/](runs/exact-denominator/README.md), [results/observables/refresh/](results/observables/refresh/), [results/formats_datasize/](results/formats_datasize/) |

## Running training experiments

Per-benchmark training configurations and commands are documented in:
- Controlled sampling and format benchmarks: [runs/exact-denominator/README.md](runs/exact-denominator/README.md) and [runs/counts_samples_decay_16_qubits.txt](runs/counts_samples_decay_16_qubits.txt)
- Released IQP models: [runs/released_proportional.md](runs/released_proportional.md)
- Conditional Curie–Weiss scaling: [experiments/condcw_scaling_recovered/README.md](experiments/condcw_scaling_recovered/README.md)
- Spectral Born machines (clock model): [experiments/spectral/README.md](experiments/spectral/README.md)
- 20-qubit Hopfield and Bernoulli models: `uv run --locked python -m experiments.precision_study.tolotti hopfield` (or `hamming`)
- Native GPU timing benchmarks: [experiments/gpu_benchmark/bench_time_vs_loss.py](experiments/gpu_benchmark/bench_time_vs_loss.py)

## Data scope

This archive includes derived scores, learning curves, distance counts, and compact parameter snapshots needed to reproduce all figures and tables. Full GPU checkpoints, optimizer states, and large external raw datasets are excluded.
