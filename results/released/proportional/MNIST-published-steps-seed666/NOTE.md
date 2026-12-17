# MNIST, published-steps, seed 666

How does the current joint sampling rank affect the released IQP model?
Train from MNIST_train.npy with the published initialization, S=50000, R=[102, 115, 118]
in bandwidth order, split in proportion to nonidentity mass.
Mixed precision, Adam, cosine decay from 0.001 over 3000 steps.
See config.yaml for gates and bandwidths. Load np.load('run.npz')['final_params']
with batch2.generators and evaluate on MNIST_test.npy with the pooled test MMD.
Mean test MMD²: 0.0012062148.
