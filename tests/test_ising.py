"""Tests for latdyn.ising. Fill in each test; it fails until you do."""

import numpy as np

from latdyn import ising, lattice


def test_delta_energy_matches_recompute():
    """For a random L = 5 configuration, delta_energy_flip at every site equals
    total_energy(after) - total_energy(before) to within 1e-12."""
    rng = np.random.default_rng(0)
    spins = rng.choice(np.array([-1, 1], dtype=np.int8), size=[5**2])
    neighbours = lattice.square_neighbours(5)

    for site in range(len(spins)):
        before = ising.total_energy(spins, neighbours, J=1, h=0.3)
        delta_E = ising.delta_energy_flip(spins, neighbours, site, J=1, h=0.3)
        spins[site] = -spins[site]
        after = ising.total_energy(spins, neighbours, J=1, h=0.3)
        assert abs(delta_E - (after - before)) < 1e-12
