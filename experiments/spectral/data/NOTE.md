# clock_d16_L6_T0.7

The d = 16 clock model of arXiv:2607.06675 (Sec. V A): E(x) = -J sum_<ij> cos(2 pi (x_i - x_j) / d) on the 6 x 6 periodic square lattice, J = 1.0, T = 0.7, sampled by Metropolis.

- `clock_d16_L6_T0.7_train.npy`, `clock_d16_L6_T0.7_test.npy`: uint8 arrays of shape (10000, 36) and (10000, 36), labels 0..15, site index row * 6 + column.
- Made by `python -m experiments.spectral.potts_data` (numpy default_rng seed 260706675); every row is the final state of its own chain, so rows are independent (no thinning). Chains start uniformly at random; one sweep is a checkerboard pass over both sublattices with uniformly random different-label proposals.
- Burn-in 2300 sweeps = max(the sweep from which hot- and cold-start block means (100 sweeps) of energy, |m| and m_x agree within 4 standard errors (1200), 5 x the e-folding time of the cold start's mean m_x (444 sweeps; the global angle, the slowest mode)), rounded up to 100. Integrated autocorrelation times at equilibrium: [4.3, 5.6, 145.5] sweeps for energy, |m|, m_x. From the random starts used here the global angle is uniform at every sweep by symmetry, so the burn-in is conservative.
- Sample means: energy/site -1.6144, |m| 0.8626, m_x -0.0027 (zero by symmetry).
- The paper does not give its burn-in, thinning, proposal or seed, so these files are not their data.
