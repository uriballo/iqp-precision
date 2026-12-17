# Graph models of the shallow-IQP paper

The 28-qubit (8-node) IQP graph models of arXiv:2511.05267 (IQP-NISQ repository), retrained with the precision paper's
guideline by `../graph_nisq.py`.

## Which models

Their repository trains ten ranked configurations per dataset (the best hyperparameter-search trials) plus an older
run, and the paper reports one per dataset. `results/analysis/simulations/sim_analysis_best_runs.csv` selected it over
all ranks and runs with sample metrics on 512 simulated shots: the highest bipartite % for Bipartite, the lowest degree
TVD for ER (`src/analysis_scripts/analyze_sim_results.py`). We retrain these selected configurations as published, each
with its own run's settings, and score their released parameters as the published reference:

| dataset | run | code version |
|---|---|---|
| Bipartite Sparse | run_20260110_121737 (1 layer) | hpo.py at 76699dd, inferred (below): one bandwidth, one run, n_ops = 200 |
| Bipartite Medium | 20260116_1608 rank_8 | hpo.py (repository): five bandwidths, three restarts |
| Bipartite Dense | run_20260110_121737 (3 layers) | hpo.py at 76699dd, inferred (below): one bandwidth, one run, n_ops = 200 |
| ER Sparse, Dense | 20260116_1609 rank_1 | hpo.py (repository) |
| ER Medium | 20260116_1609 rank_0 | hpo.py (repository) |

The repository protocol reproduces the released 20260116 parameters with their code (rank_0 to 1e-7, ER Dense rank_1
exactly; rank_8, made by recover_models.py with the rank folded into the key, was not checked). Our seeds start every
model from train_key.

## Assumptions for run_20260110_121737 (Bipartite Dense and Sparse)

The run's config and HPO study were not committed, so its protocol is inferred, and the published, published-cos and
eq budgets of these two datasets inherit the inference:
- Code: hpo/hpo.py at IQP-NISQ 76699dd, whose output format (hyperparams.yml with final_training_loss and run_id, the
  run_<id> folder) the run has: one bandwidth median * sigma_multiplier, one training run (no restarts), no init noise,
  data_key, train_key = split(split(fold_in(PRNGKey(seed), connectivity))[1]).
- The 76699dd configs themselves cannot be the run's: they fix num_layers to 2 (the run has 3, 2 and 1 layers) and cap
  the learning rate at 1e-3 (Medium has 1.6e-3).
- n_ops = n_samples = 200, fitted: at the released parameters, mmd_loss_iqp over 100 keys for n_ops = n_samples in
  {100, 200, 500, 1000, 2000} (and 200/2000 mixed) gives the joint likelihood of the three recorded final_training_loss
  values (Sparse, Medium, Dense) highest at 200 (log-likelihood 20.4; 100: 19.3, 500: 18.8, 1000: 12.9, 2000: 2.6).
  At 2000 the recorded Dense loss is 5.7 sd and Medium's 3.6 sd above the mean. The fit is flat between 100 and 500.
- 1000 training steps, as every config at 76699dd (not checked).
- Their released parameters were not reproduced (random_seed 37 or 42 with n_ops 2000 gave max |delta| 0.35).

## Reading the results

- Restart selection: theirs kept the restart with the lowest last-step training loss, a single noisy estimate. Every
  arm here keeps the lowest mean over the last 1% of steps (config.yaml: selection); all restarts' parameters are kept.
- Test graphs: 1.5-2.5% of the Bipartite test graphs equal a training graph (their generator only avoids isomorphic
  copies within one run). metrics.yaml reports the test MMD^2 with and without them (exact_test_mmd,
  exact_test_novel_mmd); the ER test sets share no graph with training.
- Bipartite Medium's published run barely moves: learning rate 6.6e-5 over 1000 steps, lr * steps = 0.066. Any gain of
  the eq arm there (273,337 steps) is a step-count effect, not an S or R effect.
- The eq arm's checkpoints (ten per restart) are scored with the exact training and test MMD^2 (checkpoint_mmd.csv),
  so overfitting over its long runs is visible.
- Eq budget: the nominal cumulative S R, identity masks counted, as Table II. IQPopt's masks are identities with
  probability (1 - p)^28 (ER's three widest bandwidths: 73-99.9%), so config.yaml also records the nonidentity budgets.

## Files

- `theirs.py`: their code in their environment (`IQP-NISQ/.venv`). `--prepare-paper` writes the starts of
  graph_nisq.py (`data/<dataset>-paper-seed<seed>.npz`); `--test-sets` writes fresh test graphs from their generators
  (`data/<dataset>-test.npy`). The rank_0 starts and runs (`--prepare`, `runs/`) belong to the earlier balance study.
- `recipe.py`: the earlier balance-rule arms on the rank_0 configurations.
- Dependencies: numpy >= 2 (np.bitwise_count), networkx, scipy, optax, pyyaml, jax (env-gpu has numpy 2.5.3,
  networkx 3.6.1, scipy 1.18.1, optax 0.2.8, pyyaml 6.0.3, jax 0.11.2, the versions tested), and in the tree
  `experiments/published_recipes/{graph_nisq.py, batch2.py, loss.py, curie_weiss/joint_rank.py}` and `graphs/data/`
  (the `*-paper-seed*.npz` starts and `*-test.npy`). IQP-NISQ is not needed to run graph_nisq.py.
