"""Pair-interaction Hamiltonian on a fixed lattice.

E = sum over bonds of V[shell of the bond, s_i, s_j]

State is an integer array of species indices 0..n-1, one per site. V is an
(n_shells, n, n) stack of symmetric matrices of pair energies, one per coordination
shell, in meV per bond. Which shell a neighbour belongs to is given by
`shell_of_column`, from `latdyn.lattice.shell_neighbours`. The Ising model is the
single-shell n = 2 case, built by `ising_pair_matrix`.

Every function here is jitted so it can be called from jitted sweeps.
"""

import numpy as np
from numba import njit


def ising_pair_matrix(J=1.0):
    """Return the 2x2 pair matrix of an Ising model with coupling J.

    Species 0 is spin -1 and species 1 is spin +1, so V[a, b] = -J * s_a * s_b.

    In alloy terms this is the interchange energy
    V_eff = V_AB - (V_AA + V_BB) / 2 = 2J, so a published interchange parameter enters
    here as J = V_eff / 2. Positive J favours like neighbours and therefore demixes;
    negative J favours unlike neighbours and orders.
    """
    return np.array([[-J, J], [J, -J]])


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
