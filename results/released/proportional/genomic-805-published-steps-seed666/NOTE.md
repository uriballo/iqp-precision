# genomic-805, published-steps, seed 666

How does the current joint sampling rank affect the released IQP model?
Train from genomic-805_train.npy with the published initialization, S=3338, R=[242, 270, 280]
in bandwidth order, split in proportion to nonidentity mass.
Mixed precision, Adam, cosine decay from 0.001 over 1000 steps.
See config.yaml for gates and bandwidths. Load np.load('run.npz')['final_params']
with batch2.generators and evaluate on genomic-805_test.npy with the pooled test MMD.
Mean test MMD²: 0.00062013294.
