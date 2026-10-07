"""Tests for latdyn.metropolis."""

import numpy as np

from latdyn import ising, lattice, metropolis


def test_running_energy_matches_recompute():
    """After many sweeps on an Lx x Ly lattice, the running energy equals total_energy(spins)."""
    Lx, Ly, beta, J, h = 5, 5, 1.0, 1.0, 1.0
    N = Lx * Ly
    n_sweeps = 100

    rng = np.random.default_rng(0)
    spins = rng.choice(np.array([-1, 1], dtype=np.int8), size=N)
    neighbours = lattice.plane_neighbours(Lx, Ly)

    energy = ising.total_energy(spins, neighbours, J, h)
    for _ in range(n_sweeps):
        energy, _ = metropolis.metropolis_sweep(spins, neighbours, beta, energy, rng, J, h)

    assert abs(energy - ising.total_energy(spins, neighbours, J, h)) < 1e-12


def test_same_seed_same_trajectory():
    """Two runs with the same seed give identical spins and energies."""
    Lx, Ly, beta, J, h = 5, 5, 1.0, 1.0, 1.0
    N = Lx * Ly

    rng_1 = np.random.default_rng(0)
    rng_2 = np.random.default_rng(0)
    spins_1 = rng_1.choice(np.array([-1, 1], dtype=np.int8), size=N)
    spins_2 = rng_2.choice(np.array([-1, 1], dtype=np.int8), size=N)
    neighbours = lattice.plane_neighbours(Lx, Ly)

    energy = ising.total_energy(spins_1, neighbours, J, h)
    energy_1, accepted_1 = metropolis.metropolis_sweep(
        spins_1, neighbours, beta, energy, rng_1, J, h
    )
    energy_2, accepted_2 = metropolis.metropolis_sweep(
        spins_2, neighbours, beta, energy, rng_2, J, h
    )

    assert (spins_1 == spins_2).all()
    assert abs(energy_1 - energy_2) < 1e-12
    assert accepted_1 == accepted_2


def exact_mean_energy_per_site(Lx, Ly, beta, J, h):
    """Exact <E>/N by summing over all 2**N spin states."""
    N = Lx * Ly
    neighbours = lattice.plane_neighbours(Lx, Ly)
    # Row c holds the spins of state c: bit i of c gives spin i (0 -> -1, 1 -> +1).
    states = np.arange(2**N)[:, None]
    spins = (((states >> np.arange(N)) & 1) * 2 - 1).astype(np.int8)
    # All neighbours, bond sum halved.
    bond_sum = (spins[:, :, None] * spins[:, neighbours]).sum(axis=(1, 2))
    energies = -J * 0.5 * bond_sum - h * spins.sum(axis=1)
    # Subtract the minimum energy before exponentiating to avoid overflow.
    weights = np.exp(-beta * (energies - energies.min()))
    return (weights * energies).sum() / weights.sum() / N


def test_exact_enumeration():
    """On an Lx x Ly lattice (2**N states), the exact <E>/N agrees with a
    Metropolis estimate within 4 blocking standard errors."""
    Lx, Ly, beta, J, h = 4, 4, 0.3, 1.0, 0.1
    N = Lx * Ly
    exact = exact_mean_energy_per_site(Lx, Ly, beta, J, h)

    rng = np.random.default_rng(42)
    neighbours = lattice.plane_neighbours(Lx, Ly)
    spins = np.ones(N, dtype=np.int8)
    energy = ising.total_energy(spins, neighbours, J, h)

    n_burn, n_blocks, block_length = 1_000, 20, 1_000
    for _ in range(n_burn):
        energy, _ = metropolis.metropolis_sweep(spins, neighbours, beta, energy, rng, J, h)

    samples = np.empty(n_blocks * block_length)
    for t in range(samples.size):
        energy, _ = metropolis.metropolis_sweep(spins, neighbours, beta, energy, rng, J, h)
        samples[t] = energy / N

    # Blocking: block means are close to independent if blocks are much longer
    # than the autocorrelation time, so their spread gives the standard error.
    block_means = samples.reshape(n_blocks, block_length).mean(axis=1)
    mc_mean = block_means.mean()
    std_error = block_means.std(ddof=1) / np.sqrt(n_blocks)

    assert std_error > 0
    assert abs(mc_mean - exact) < 4 * std_error, (
        f"exact {exact:.5f}, Metropolis {mc_mean:.5f} +- {std_error:.5f}"
    )
