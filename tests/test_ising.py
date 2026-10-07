"""Tests for latdyn.ising."""

import numpy as np

from latdyn import ising, lattice


def test_delta_energy_matches_recompute():
    """For a random Lx x Ly configuration, delta_energy_flip at every site equals
    total_energy(after) - total_energy(before) to within 1e-12."""
    Lx, Ly, J, h = 5, 5, 1.0, 0.3
    N = Lx * Ly

    rng = np.random.default_rng(0)
    spins = rng.choice(np.array([-1, 1], dtype=np.int8), size=N)
    neighbours = lattice.plane_neighbours(Lx, Ly)

    for site in range(N):
        before = ising.total_energy(spins, neighbours, J, h)
        delta_E = ising.delta_energy_flip(spins, neighbours, site, J, h)
        spins[site] = -spins[site]
        after = ising.total_energy(spins, neighbours, J, h)
        assert abs(delta_E - (after - before)) < 1e-12
