"""Tests for latdyn.metropolis. Fill in each test; it fails until you do."""


def test_running_energy_matches_recompute():
    """After many sweeps, the running energy equals total_energy(spins)."""
    raise NotImplementedError


def test_same_seed_same_trajectory():
    """Two runs with the same seed give identical spins and energies."""
    raise NotImplementedError


def test_exact_enumeration():
    """On 4 x 4 (65,536 states), the exact <E>/N at beta = 0.3 agrees with a
    Metropolis estimate within a few blocking standard errors."""
    raise NotImplementedError
