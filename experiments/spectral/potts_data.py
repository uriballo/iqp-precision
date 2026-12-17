"""The clock-model data of the spectral Born machine paper (arXiv:2607.06675, Sec. V A), regenerated.

Their setting: d = 16 clock model, E(x) = -J sum_<ij> cos(2 pi (x_i - x_j) / d) on the 6 x 6 periodic square lattice,
J = 1, T = 0.7, Metropolis Monte Carlo, 10^4 training and 10^4 test configurations. They give neither burn-in nor
thinning. Here every configuration is the last state of its own chain (2 x 10^4 independent chains from uniform random
starts), so no thinning is needed, and the burn-in comes from a mixing check (check()): chains from random (hot) and
aligned (cold) starts, the sweep from which their ensemble means of energy, |m| and m_x agree, and the relaxation time of
the cold start's m_x. One sweep is a checkerboard pass over both sublattices; a move proposes a uniformly
random different label.

    python -m experiments.spectral.potts_data --check     mixing check only (prints, writes nothing)
    python -m experiments.spectral.potts_data             check, then data/clock_d16_L6_T0.7_{train,test}.npy
"""

import sys
from pathlib import Path

import numpy as np

D, L, J, T = 16, 6, 1.0, 0.7
N_TRAIN = N_TEST = 10_000
SEED = 2607_06675
CHECK_CHAINS, CHECK_SWEEPS, BLOCK = 2000, 3000, 100
DATA = Path(__file__).parent / "data"
NAME = f"clock_d{D}_L{L}_T{T}"


def sweep(x, rng, beta):
    """One Metropolis sweep: both checkerboard sublattices, each a vectorised update of all chains."""
    angle = 2 * np.pi / D
    for parity in (0, 1):
        rows, cols = np.nonzero((np.add.outer(np.arange(L), np.arange(L)) % 2) == parity)
        current = x[:, rows, cols]
        proposal = (current + rng.integers(1, D, current.shape)) % D
        delta = np.zeros(current.shape)
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = x[:, (rows + dr) % L, (cols + dc) % L]
            delta -= J * (np.cos(angle * (proposal - n)) - np.cos(angle * (current - n)))
        accept = rng.random(current.shape) < np.exp(-beta * delta)
        x[:, rows, cols] = np.where(accept, proposal, current)


def observables(x):
    """Energy per site, |m| and m_x per chain."""
    angle = 2 * np.pi / D
    energy = -J * (np.cos(angle * (x - np.roll(x, 1, 1))) + np.cos(angle * (x - np.roll(x, 1, 2)))).sum((1, 2))
    mx, my = np.cos(angle * x).mean((1, 2)), np.sin(angle * x).mean((1, 2))
    return np.stack([energy / L**2, np.hypot(mx, my), mx], 1)


def tau_int(series):
    """Integrated autocorrelation time per observable from (sweeps, chains, observables), Sokal's window c = 6."""
    s = series - series.mean(0)
    n = len(s)
    power = np.abs(np.fft.rfft(s, 2 * n, axis=0)) ** 2
    acf = np.fft.irfft(power, axis=0)[:n].mean(1) / np.arange(n, 0, -1)[:, None]  # mean over chains
    rho = acf / acf[0]
    taus = []
    for k in range(s.shape[2]):
        tau = 0.5
        for t in range(1, n // 4):
            tau += rho[t, k]
            if t >= 6 * tau:
                break
        taus.append(tau)
    return np.array(taus)


def check(rng):
    """Agreement sweep: the first 100-sweep block from which hot- and cold-start block means of every observable stay
    within 4 standard errors. tau_exp: e-folding time of the cold start's mean m_x (the global angle, the slowest
    mode), fitted while above 10 standard errors. tau_int of each observable over the second half."""
    beta = 1 / T
    hot = rng.integers(0, D, (CHECK_CHAINS, L, L))
    cold = np.zeros((CHECK_CHAINS, L, L), np.int64)
    traces = []
    for _ in range(CHECK_SWEEPS):
        sweep(hot, rng, beta)
        sweep(cold, rng, beta)
        traces.append((observables(hot), observables(cold)))
    h = np.array([a for a, _ in traces])  # sweeps x chains x 3
    c = np.array([b for _, b in traces])
    blocks = lambda x: x.reshape(CHECK_SWEEPS // BLOCK, BLOCK, *x.shape[1:]).mean(1)
    hb, cb = blocks(h), blocks(c)
    gap = np.abs(hb.mean(1) - cb.mean(1)) / np.sqrt((hb.var(1) + cb.var(1)) / CHECK_CHAINS)
    bad = np.nonzero((gap > 4).any(1))[0]
    agree = (int(bad[-1]) + 1) * BLOCK if len(bad) else 0
    mx, se = c[:, :, 2].mean(1), c[:, :, 2].std(1) / np.sqrt(CHECK_CHAINS)
    above = np.nonzero(mx > 10 * se)[0]
    above = above[: np.argmax(np.diff(above) > 1) + 1] if np.any(np.diff(above) > 1) else above
    tau_exp = -1 / np.polyfit(above[len(above) // 4:], np.log(mx[above[len(above) // 4:]]), 1)[0]
    taus = tau_int(np.concatenate([h[CHECK_SWEEPS // 2:], c[CHECK_SWEEPS // 2:]], 1))
    print(f"mixing check ({CHECK_CHAINS} chains per start, {CHECK_SWEEPS} sweeps): block means agree from sweep "
          f"{agree}; cold-start m_x decays with tau_exp {tau_exp:.0f} sweeps")
    for name, k in (("energy/site", 0), ("|m|", 1), ("m_x", 2)):
        print(f"  {name:12s} hot {h[-500:, :, k].mean():+.4f}  cold {c[-500:, :, k].mean():+.4f}  "
              f"tau_int {taus[k]:.1f} sweeps")
    print("  |hot - cold| / s.e. per block:", np.round(gap.max(1), 1).tolist())
    return agree, tau_exp, taus


def main(only_check):
    rng = np.random.default_rng(SEED)
    agree, tau_exp, taus = check(rng)
    burn_in = int(np.ceil(max(agree, 5 * tau_exp) / 100) * 100)
    print(f"burn-in = max(agreement sweep, 5 tau_exp), rounded up to 100: {burn_in} sweeps")
    if only_check:
        return
    x = rng.integers(0, D, (N_TRAIN + N_TEST, L, L))
    for _ in range(burn_in):
        sweep(x, rng, 1 / T)
    rows = x.reshape(len(x), L * L).astype(np.uint8)  # site index = row * L + column
    stats = observables(x)
    DATA.mkdir(exist_ok=True)
    np.save(DATA / f"{NAME}_train.npy", rows[:N_TRAIN])
    np.save(DATA / f"{NAME}_test.npy", rows[N_TRAIN:])
    (DATA / "NOTE.md").write_text(
        f"# {NAME}\n\nThe d = {D} clock model of arXiv:2607.06675 (Sec. V A): E(x) = -J sum_<ij> cos(2 pi (x_i - x_j)"
        f" / d) on the {L} x {L} periodic square lattice, J = {J}, T = {T}, sampled by Metropolis.\n\n"
        f"- `{NAME}_train.npy`, `{NAME}_test.npy`: uint8 arrays of shape ({N_TRAIN}, {L * L}) and ({N_TEST}, "
        f"{L * L}), labels 0..{D - 1}, site index row * {L} + column.\n"
        f"- Made by `python -m experiments.spectral.potts_data` (numpy default_rng seed {SEED}); every row is the "
        f"final state of its own chain, so rows are independent (no thinning). Chains start uniformly at random; one "
        f"sweep is a checkerboard pass over both sublattices with uniformly random different-label proposals.\n"
        f"- Burn-in {burn_in} sweeps = max(the sweep from which hot- and cold-start block means (100 sweeps) of "
        f"energy, |m| and m_x agree within 4 standard errors ({agree}), 5 x the e-folding time of the cold start's mean "
        f"m_x ({tau_exp:.0f} sweeps; the global angle, the slowest mode)), rounded up to 100. Integrated "
        f"autocorrelation times at equilibrium: {np.round(taus, 1).tolist()} sweeps for energy, |m|, m_x. From the "
        f"random starts used here the global angle is uniform at every sweep by symmetry, so the burn-in is "
        f"conservative.\n"
        f"- Sample means: energy/site {stats[:, 0].mean():.4f}, |m| {stats[:, 1].mean():.4f}, m_x "
        f"{stats[:, 2].mean():+.4f} (zero by symmetry).\n"
        f"- The paper does not give its burn-in, thinning, proposal or seed, so these files are not their data.\n")
    print(f"wrote {DATA / NAME}_{{train,test}}.npy; energy/site {stats[:, 0].mean():.4f}, |m| {stats[:, 1].mean():.4f}")


if __name__ == "__main__":
    main("--check" in sys.argv[1:])
