"""Tests for latdyn.sweep."""

import itertools

import numpy as np
import pytest

from latdyn import hamiltonian, lattice, moves, sweep

# A 3 x 3 x 3 cube keeps every neighbour distinct, and 5 sites of species 1 keep the
# number of fixed-composition states (27 choose 5 = 80730) small enough to enumerate.
SWAP_MOVES = [moves.any_pair, moves.nearest_neighbour]
SWAP_MOVE_IDS = ["any", "nn"]
LENGTHS = (3, 3, 3)
N_SPECIES_1 = 5
J = 1.0
BETA = 0.5


def exact_mean_energy_per_site(neighbours, shell_of_column, V, n1, beta):
    """Return the exact <E>/N over configurations holding exactly n1 sites of species 1.

    Swaps conserve composition, so the Boltzmann average a swap sweep samples runs over
    the (N choose n1) configurations of fixed composition, not over all species
    assignments.

    Parameters
    ----------
    neighbours : numpy.ndarray of int, shape (N, z)
    shell_of_column : numpy.ndarray of int, shape (z,)
        Shell index of each column of `neighbours`.
    V : numpy.ndarray, shape (n_shells, n, n)
        Symmetric pair-energy matrix per shell.
    n1 : int
        Number of sites holding species 1.
    beta : float
        Inverse temperature.

    Returns
    -------
    float
    """
    n_sites = neighbours.shape[0]
    occupied = np.array(list(itertools.combinations(range(n_sites), n1)), dtype=np.int64)
    states = np.zeros((occupied.shape[0], n_sites), dtype=np.int8)
    states[np.arange(occupied.shape[0])[:, None], occupied] = 1

    # Each bond is counted from both ends and halved, as in hamiltonian.total_energy.
    energies = 0.5 * V[shell_of_column[None, None, :],
                       states[:, :, None],
                       states[:, neighbours]].sum(axis=(1, 2))
    # Subtract the minimum energy before exponentiating to avoid overflow.
    weights = np.exp(-beta * (energies - energies.min()))
    return (weights * energies).sum() / weights.sum() / n_sites


# One and two shells, so the shell bookkeeping is covered as well as the sampling. A
# 3x3x3 cubic box legally supports shells 1-3.
SHELL_CASES = {
    "1shell": np.array([[[-J, J], [J, -J]]]),
    "2shell": np.array([[[-J, J], [J, -J]], [[0.3 * J, -0.2 * J], [-0.2 * J, 0.1 * J]]]),
}


@pytest.mark.parametrize("move", SWAP_MOVES, ids=SWAP_MOVE_IDS)
@pytest.mark.parametrize("shells", list(SHELL_CASES), ids=list(SHELL_CASES))
def test_exact_enumeration(move, shells):
    """Both swap proposals sample the fixed-composition Boltzmann distribution, so the
    Metropolis estimate of <E>/N agrees with the exact sum within 4 blocking standard
    errors, at conserved composition. Checked for one and for two interaction shells."""
    V = SHELL_CASES[shells]
    table = lattice.shell_neighbours(LENGTHS, V.shape[0], "cubic")
    neighbours, shell_of_column = table.table, table.shell_of_column
    N = neighbours.shape[0]
    move_neighbours = np.ascontiguousarray(neighbours[:, :table.shell_sizes[0]])
    exact = exact_mean_energy_per_site(neighbours, shell_of_column, V, N_SPECIES_1, BETA)

    rng = np.random.default_rng(42)
    species = np.zeros(N, dtype=np.int8)
    species[rng.choice(N, size=N_SPECIES_1, replace=False)] = 1
    energy = hamiltonian.total_energy(species, neighbours, shell_of_column, V)

    n_burn, n_blocks, block_length = 2_000, 20, 2_000
    for _ in range(n_burn):
        energy, _ = sweep.sweep(species, neighbours, shell_of_column, V, BETA, energy,
                                rng, move, move_neighbours)

    samples = np.empty(n_blocks * block_length)
    for t in range(samples.size):
        energy, _ = sweep.sweep(species, neighbours, shell_of_column, V, BETA, energy,
                                rng, move, move_neighbours)
        samples[t] = energy / N

    # Blocking: block means are close to independent if blocks are much longer than the
    # autocorrelation time, so their spread gives the standard error.
    block_means = samples.reshape(n_blocks, block_length).mean(axis=1)
    mc_mean = block_means.mean()
    std_error = block_means.std(ddof=1) / np.sqrt(n_blocks)

    assert species.sum() == N_SPECIES_1
    assert std_error > 0
    assert abs(mc_mean - exact) < 4 * std_error, (
        f"exact {exact:.5f}, Metropolis {mc_mean:.5f} +- {std_error:.5f}"
    )


@pytest.mark.parametrize("move", SWAP_MOVES, ids=SWAP_MOVE_IDS)
def test_uniform_configuration_reports_zero_acceptance(move):
    """A single-species configuration offers no swap that changes anything, so every
    sweep must report zero accepted moves and leave the energy untouched.

    Exchanging equal species costs no energy, and the Metropolis rule accepts every
    dE = 0 proposal, so these null swaps reach the acceptance counter and have to be
    excluded there. This pins that accounting: without it the reported acceptance
    measures the density of same-species pairs rather than the mobility of the chain,
    and rises towards 1 as the system freezes.
    """
    table = lattice.shell_neighbours(LENGTHS, 1, "cubic")
    neighbours, shell_of_column = table.table, table.shell_of_column
    V = hamiltonian.ising_pair_matrix(J)[None]

    rng = np.random.default_rng(0)
    species = np.zeros(neighbours.shape[0], dtype=np.int8)
    energy = hamiltonian.total_energy(species, neighbours, shell_of_column, V)

    for _ in range(100):
        energy, n_accepted = sweep.sweep(species, neighbours, shell_of_column, V, BETA,
                                         energy, rng, move)
        assert n_accepted == 0
        assert energy == hamiltonian.total_energy(species, neighbours, shell_of_column, V)
