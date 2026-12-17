# genomic-805-joint-seed666-long-cos-eq-fewer-lrlinear

Batch 2 convergence check: batch2.py's joint arm on genomic-805 (S [3338, 3338, 3338], R [729, 729, 729], C [208.4, 718.1, 3334.4], precision: the paper's recipe, batch2.RECIPE, as every arm here; Batch 2 ran s-only and r-only in fp32), seed 666, trained for 411 steps (exactly format-only's cumulative S R over the published steps (fewer steps)) with the stopping rule off, learning rate cosine decay to zero from 0.00243 (linear rule), checkpoints every 250 steps. Question: does the arm's test MMD still change after the Batch 2 stopping point, and how does it compare with the other arms at equal steps and at equal S R. Outcome: checkpoint_test_mmd.csv and test_mmd.csv (gpu_recipe.test_mmd at multiples of 500 steps and the final parameters); final logged loss 0.0004561, 295 s.

Load: `np.load('run.npz')['final_params']` or checkpoints/step<t>.npy, the parameters of IQPopt's `IqpSimulator(n, local_gates(n, 2), spin_sym=False)`.
