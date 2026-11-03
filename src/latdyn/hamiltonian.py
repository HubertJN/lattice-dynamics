"""Pair-interaction Hamiltonian on a fixed lattice.

E = sum over bonds of V[shell of the bond, s_i, s_j]

State is an integer array of species indices 0..n-1, one per site. V is an
(n_shells, n, n) stack of symmetric matrices of pair energies, one per coordination
shell, in meV per bond. Which shell a neighbour belongs to is given by
`shell_of_column`, from `latdyn.lattice.shell_neighbours`.

Every function here is jitted so it can be called from jitted sweeps.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def total_energy(species, neighbours, shell_of_column, V):
    """Return the total energy of a configuration.

    Each bond is visited from both ends, so the sum is halved.
    """
    bond_sum = 0.0
    for i in range(neighbours.shape[0]):
        a = species[i]
        for k in range(neighbours.shape[1]):
            bond_sum += V[shell_of_column[k], a, species[neighbours[i, k]]]
    return 0.5 * bond_sum


@njit(cache=True)
def delta_energy_swap(species, neighbours, shell_of_column, V, i, j):
    """Return the energy change from swapping the species on sites i and j.

    Works for any pair of sites, neighbouring or not. Bonds between i and j
    themselves are unchanged by the swap (V is symmetric), so they are skipped.

    One shell lookup serves both halves of the sum because column k is the same offset
    from i as it is from j, and so belongs to the same shell.

    Three kinds of bond are skipped, each because the swap leaves the total unchanged:
    the i-j bond itself, since V is symmetric; and the self-bonds i-i and j-j, which a
    box too small for its interaction range creates. The self-bonds move from V[a, a] to
    V[b, b] at site i and back again at site j, so their contributions cancel and the
    correct delta from them is zero. Skipping them keeps this function consistent with
    total_energy even on an undersized box.
    """
    a = species[i]
    b = species[j]
    if a == b:
        return 0.0

    delta = 0.0
    for k in range(neighbours.shape[1]):
        s = shell_of_column[k]
        n = neighbours[i, k]
        if n != j and n != i:
            delta += V[s, b, species[n]] - V[s, a, species[n]]
        n = neighbours[j, k]
        if n != i and n != j:
            delta += V[s, a, species[n]] - V[s, b, species[n]]
    return delta


@njit(cache=True)
def delta_energy_flip(species, neighbours, shell_of_column, V, i, new_species):
    """Return the energy change from changing the species on site i to `new_species`."""
    a = species[i]
    b = new_species

    if a == b:
        return 0.0

    delta = 0.0
    for k in range(neighbours.shape[1]):
        s = shell_of_column[k]
        n = neighbours[i, k]
        if n != i:
            delta += V[s, b, species[n]] - V[s, a, species[n]]

    return delta