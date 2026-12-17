# 2D_ising, published-steps, seed 666

How does the current joint sampling rank affect the released IQP model?
Train from 2D_ising_train.npy with the published initialization, S=5000, R=[20, 18]
in bandwidth order, split in proportion to nonidentity mass.
Mixed precision, Adam, cosine decay from 0.001 over 16000 steps.
See config.yaml for gates and bandwidths. Load np.load('run.npz')['final_params']
with batch2.generators and evaluate on 2D_ising_test.npy with the pooled test MMD.
Mean test MMD²: 7.7261957e-05.
