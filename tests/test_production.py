"""Checks on production Wang-Landau against exact enumeration of the 3 x 3 Ising model."""

import numpy as np
import pytest
from scipy.special import logsumexp
from test_sweeps import all_energies, ising_flip_model

from latdyn import production, units

BETAS = (0.25, 0.35, 0.45)
N_BLOCKS_PER_WALKER = 20


def test_bin_width_is_range_over_n_bins_or_the_cap():
    """The width is (e_max - e_min) / n_bins unless that spans more than cap k T_min."""
    beta_max, n_sites = 2.0, 10
    assert production.bin_width(-1.0, 1.0, 100, beta_max, n_sites) == pytest.approx(0.02)
    # 2 / 4 = 0.5 per site is wider than 5 / (beta_max n_sites) = 0.25.
    assert production.bin_width(-1.0, 1.0, 4, beta_max, n_sites) == pytest.approx(0.25)


def reweighted(energies, ln_g, beta, n_sites):
    """Return <E> and C / N from samples of energy per site, weighted by exp(-beta E + ln g)."""
    log_w = -beta * n_sites * energies + ln_g
    w = np.exp(log_w - logsumexp(log_w))
    mean = w @ energies
    return mean * n_sites, beta**2 * n_sites * (w @ (energies - mean) ** 2)


def blocked_reweighted(samples, beta, n_sites):
    """Return (<E>, its error, C / N, its error) from reweighted estimates on contiguous
    blocks of each walker's samples."""
    estimates = []
    for _, walker in samples.groupby("walker"):
        energies, ln_g = walker["energy"].to_numpy(), walker["ln_g"].to_numpy()
        for rows in np.array_split(np.arange(len(walker)), N_BLOCKS_PER_WALKER):
            estimates.append(reweighted(energies[rows], ln_g[rows], beta, n_sites))
    estimates = np.array(estimates)
    errors = estimates.std(axis=0, ddof=1) / np.sqrt(len(estimates))
    return estimates[:, 0].mean(), errors[0], estimates[:, 1].mean(), errors[1]


@pytest.mark.parametrize("n_walkers", [1, 4])
def test_wang_landau_matches_enumeration(n_walkers):
    """Reweighted <E> and C match the exact values within 4 blocking standard errors, with
    one walker and with four sharing their statistics. Reweighting with the ln g the
    samples were drawn with is exact for any ln g, so the error is statistical only."""
    shells, mdl, _, species, energy = ising_flip_model()
    energies = all_energies(shells)
    n = mdl.n_sites
    t_min, t_max = (1 / (units.K_B * beta) for beta in (max(BETAS) + 0.05, min(BETAS) - 0.05))

    result = production.wang_landau(
        species, energy, np.random.default_rng(1), mdl, t_min, t_max, 8, n_bins=16,
        n_walkers=n_walkers, wl_sweeps=20_000, n_samples=40_000 // n_walkers, progress=False
    )

    for beta in BETAS:
        p = np.exp(-beta * energies - logsumexp(-beta * energies))
        exact_e = p @ energies
        exact_c = beta**2 * (p @ (energies - exact_e) ** 2) / n
        mean_e, error_e, c, error_c = blocked_reweighted(result["samples"], beta, n)
        assert abs(mean_e - exact_e) < 4 * error_e, f"beta {beta}: <E> {mean_e}, exact {exact_e}"
        assert abs(c - exact_c) < 4 * error_c, f"beta {beta}: C {c}, exact {exact_c}"
