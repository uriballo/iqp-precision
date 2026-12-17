# dwave, published-steps, seed 666

How does the current joint sampling rank affect the released IQP model?
Train from dwave_train.npy with the published initialization, S=10000, R=[32, 35, 37]
in bandwidth order, split in proportion to nonidentity mass.
Mixed precision, Adam, cosine decay from 0.001 over 2500 steps.
See config.yaml for gates and bandwidths. Load np.load('run.npz')['final_params']
with batch2.generators and evaluate on dwave_test.npy with the pooled test MMD.
Mean test MMD²: 0.0069437198.
