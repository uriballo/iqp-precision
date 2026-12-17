# kurkin-n14-theirs-seed4-cos-eq

Kurkin et al.'s 14-bit parity-check benchmark (arXiv:2510.08476, App. H), Gaussian kernel sigma = 1e-6, every generator up to weight 6 (6475 parameters), IQPopt covariance init, Adam 1e-3, 26640 steps; S = 1000, R = 1000 (C = 1331.1), arm 'theirs' {'gemm_inputs': 'fp32', 'phases': 'fp32', 'cosines': 'fp32', 'ratios': 'fp32', 'statistics': 'fp32', 'phase_gradient': 'fp32'}; seed 4 sets the draws of observables and reference samples.

Exact TVD to the uniform law on the code: lowest 0.5733, final 0.5733. Their Gaussian baseline (lowest, S = R = 1000): 0.378 / 0.620 / 0.733 at 12 / 14 / 16 bits.

Load: `z = np.load('run.npz')`; `z['theta_26640']` are the final parameters for `z['generators']` (|0...0> input); `experiments.precision_study.kurkin.tvd(theta, generators, n, code)` evaluates them, with `code = dataset(n)[0]`.
