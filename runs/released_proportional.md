# Released IQP models

The model and dataset source is [XanaduAI/scaling-gqml at 8e5620c](https://github.com/XanaduAI/scaling-gqml/tree/8e5620c/paper).
The aggregate results in this repository suffice to rebuild Table I. Training requires the original data.
Follow the upstream download scripts and the input directory layout in
`experiments/published_recipes/build_datasets.py`. From the repository root:

```sh
uv run --with pandas --with scikit-learn --with h5py python experiments/published_recipes/build_datasets.py
uv run --locked python -m experiments.published_recipes.distance_counts 2D_ising genomic-805 dwave scale_free MNIST
uv run --locked python -m experiments.published_recipes.released_ranks 2D_ising genomic-805 dwave scale_free MNIST
```

The second command checks the aggregate distance counts. The last recomputes `runs/released_joint_ranks.txt`.
The proportional reruns use four seeds (666, 1, 2 and 3) and the original initialization. The queues
`released_joint_followup1.txt` and `released_joint_followup2.txt` give dataset, seed and budget. A final 1 matches total
sample–observable pairs and a 0 preserves the original number of steps. Only the large models use both budgets.

These runs used ROCm JAX 0.11.0, Optax 0.2.8, PyYAML 6.0.3 and
[iqp-cond at 2f77788](https://github.com/uriballo/iqp-cond/tree/2f77788). The project-specific container image is local.
To reproduce the backend, copy that checkout's src/iqp_cond to gpu/direct/iqp_cond and apply
`patch -p1 < runs/released_joint_rocm.patch` to enable bf16 multiplication on the ROCm backend.
With these dependencies installed and the training and test files in place, run from the study root:

```sh
PYTHONPATH=gpu/direct:. bash runs/released_proportional_decay.sh runs/released_joint_followup1.txt
PYTHONPATH=gpu/direct:. bash runs/released_proportional_decay.sh runs/released_joint_followup2.txt
```

Each run writes its configuration, checkpoint state, final parameters and full-test scores under
`experiments/released-proportional-decay/`. The compact release keeps configs and scores in
`results/released/proportional/`. See [the evaluation notes](../results/released/README.md).
