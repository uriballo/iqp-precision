# scale_free, published-steps, seed 666

How does the current joint sampling rank affect the released IQP model?
Train from scale_free_train.npy with the published initialization, S=20000, R=[40, 45, 46]
in bandwidth order, split in proportion to nonidentity mass.
Mixed precision, Adam, cosine decay from 0.001 over 2000 steps.
See config.yaml for gates and bandwidths. Load np.load('run.npz')['final_params']
with batch2.generators and evaluate on scale_free_test.npy with the pooled test MMD.
Mean test MMD²: 0.0070050919.
