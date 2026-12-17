# scale_free-format-only-seed666-long-cos-peakx2.3585

Batch 2 convergence check: batch2.py's format-only arm on scale_free (S [1000, 1000, 1000], R [1000, 1000, 1000], C [23.9, 109.9, 19909.3], precision: the paper's recipe, batch2.RECIPE, as every arm here; Batch 2 ran s-only and r-only in fp32), seed 666, trained for 2000 steps (Batch 2's step budget) with the stopping rule off, learning rate cosine decay to zero from 0.00236, checkpoints every 250 steps. Question: does the arm's test MMD still change after the Batch 2 stopping point, and how does it compare with the other arms at equal steps and at equal S R. Outcome: checkpoint_test_mmd.csv and test_mmd.csv (gpu_recipe.test_mmd at multiples of 500 steps and the final parameters); final logged loss 0.006414, 676 s.

Load: `np.load('run.npz')['final_params']` or checkpoints/step<t>.npy, the parameters of IQPopt's `IqpSimulator(n, local_gates(n, 2), spin_sym=False)`.
