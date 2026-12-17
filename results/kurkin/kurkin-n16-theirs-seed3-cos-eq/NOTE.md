# kurkin-n16-theirs-seed3-cos-eq

Kurkin et al.'s 16-bit parity-check benchmark (arXiv:2510.08476, App. H), Gaussian kernel sigma = 1e-6, every generator up to weight 6 (14892 parameters), IQPopt covariance init, Adam 1e-3, 35680 steps; S = 1000, R = 1000 (C = 1784.0), arm 'theirs' {'gemm_inputs': 'fp32', 'phases': 'fp32', 'cosines': 'fp32', 'ratios': 'fp32', 'statistics': 'fp32', 'phase_gradient': 'fp32'}; seed 3 sets the draws of observables and reference samples.

Exact TVD to the uniform law on the code: lowest 0.7275, final 0.7367. Their Gaussian baseline (lowest, S = R = 1000): 0.378 / 0.620 / 0.733 at 12 / 14 / 16 bits.

Load: `z = np.load('run.npz')`; `z['theta_35680']` are the final parameters for `z['generators']` (|0...0> input); `experiments.precision_study.kurkin.tvd(theta, generators, n, code)` evaluates them, with `code = dataset(n)[0]`.
