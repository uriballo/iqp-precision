# Released-model scores

Run `uv run --locked python -m analysis.proportional` at the repository root to reproduce Table I.
The [run plan](../../runs/released_proportional.md) describes the training data, budgets and four paired seeds.
The five `*_distances.npz` files contain aggregate Hamming distance counts for the training sets.
MNIST also includes test and cross-split counts. No individual genomic records are needed for the analysis.

The retrained baseline uses `runs/*-format-only-seed*-long-cos-eq/test_mmd_pooled.csv`.
The guideline uses `proportional/*/test_mmd_pooled.csv` with the configuration beside each score.
All comparisons use the full test set. For 16-qubit Ising, averaging scores from separate test chunks changes
the test–test term. The historical chunk scores in `exact_eval.csv` and `reproduce_2D_ising.csv` are excluded.
The original circuit's full-test scores are in `released_parameters/published_2D_ising_exact_pooled.csv`.

Run `uv run --locked python -m analysis.ising` to check the ten bandwidths for each of the eight retrained
Ising circuits in `ising_fits.npz`. To verify the original circuit too, download the
[released parameters](https://raw.githubusercontent.com/XanaduAI/scaling-gqml/8e5620c/paper/training/trained_parameters/params_IqpSimulator_2D_ising.pkl)
and pass the local file path as the final argument. The script checks the SHA-256 digest and reads the numeric
buffer without executing the pickle.
