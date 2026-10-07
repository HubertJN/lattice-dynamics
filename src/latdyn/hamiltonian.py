"""Pair-interaction Hamiltonian on a fixed lattice.

E = sum over nearest-neighbour bonds of V[s_i, s_j]

State is an integer array of species indices 0..n-1, one per site. V is an
(n, n) symmetric matrix of pair energies. The Ising model is the n = 2 case,
built by `ising_pair_matrix`.

Every function here is jitted so it can be called from jitted sweeps.
"""

import numpy as np
from numba import njit


def ising_pair_matrix(J=1.0):
    """Return the 2x2 pair matrix of an Ising model with coupling J.

    Species 0 is spin -1 and species 1 is spin +1, so V[a, b] = -J * s_a * s_b.
    """
    return np.array([[-J, J], [J, -J]])


@njit(cache=True)
def total_energy(species, neighbours, V):
    """Return the total energy of a configuration.

    Each bond is visited from both ends, so the sum is halved.
    """
    bond_sum = 0.0
    for i in range(neighbours.shape[0]):
        a = species[i]
        for k in range(neighbours.shape[1]):
            bond_sum += V[a, species[neighbours[i, k]]]
    return 0.5 * bond_sum


@njit(cache=True)
def delta_energy_swap(species, neighbours, V, i, j):
    """Return the energy change from swapping the species on sites i and j.

    Works for any pair of sites, neighbouring or not. Bonds between i and j
    themselves are unchanged by the swap (V is symmetric), so they are skipped.
    """
    a = species[i]
    b = species[j]
    if a == b:
        return 0.0

    delta = 0.0
    for k in range(neighbours.shape[1]):
        n = neighbours[i, k]
        if n != j:
            delta += V[b, species[n]] - V[a, species[n]]
        n = neighbours[j, k]
        if n != i:
            delta += V[a, species[n]] - V[b, species[n]]
    return delta
