"""Sweep algorithms: one function per algorithm, called as `sweeps.metropolis` and so on.

A sweep is N proposed moves. What a move is, and how its energy change is computed, comes
from a `latdyn.dynamics.Dynamics`, which has already checked that the pieces fit together.

metropolis   accept each move with probability min(1, exp(-beta dE))
"""

import numpy as np
from numba import njit


def metropolis(species, neighbours, shell_of_column, V, beta, energy, rng, dynamics):
    """Run one Metropolis sweep in place and return (new_energy, n_accepted).

    Parameters
    ----------
    species : numpy.ndarray of int, shape (N,)
        Configuration, modified in place.
    neighbours : numpy.ndarray of int, shape (N, z)
        Every shell the energy accounts for.
    shell_of_column : numpy.ndarray of int, shape (z,)
        Shell index of each column of `neighbours`.
    V : numpy.ndarray, shape (n_shells, n, n)
        Symmetric pair-energy matrix per shell.
    beta : float
        Inverse temperature.
    energy : float
        Energy of the configuration on entry.
    rng : numpy.random.Generator
    dynamics : latdyn.dynamics.Dynamics
        The kind of move, its proposal, its energy change and the table the proposal
        samples from. Its `n_species` must match the species count of `V`, and its
        geometry the length of `species`.

    Raises
    ------
    ValueError
        If `dynamics.n_species` differs from the species count of `V`, or `dynamics` was
        built for a lattice with a different number of sites than `species`.
    """
    n_species = V.shape[1]
    if dynamics.n_species != n_species:
        raise ValueError(
            f"dynamics was built for {dynamics.n_species} species but V has {n_species}"
        )
    if dynamics.move_neighbours.shape[0] != species.shape[0]:
        raise ValueError(
            f"dynamics was built for {dynamics.move_neighbours.shape[0]} sites but species "
            f"has {species.shape[0]}"
        )

    n = species.shape[0]
    sites = rng.integers(0, n, size=n)
    u = rng.random(n)
    log_u = np.log(rng.random(n))
    delta_total, n_accepted = metropolis_kernel(
        species, neighbours, shell_of_column, V, beta, sites, u, log_u, dynamics.move,
        dynamics.move_neighbours, dynamics.delta_fn, n_species, dynamics.is_flip
    )
    return energy + delta_total, n_accepted


@njit(cache=True)
def metropolis_kernel(species, neighbours, shell_of_column, V, beta, sites, u, log_u,
                      move, move_neighbours, delta_fn, n_species, is_flip):
    """Propose and test one move per entry of `sites`; return (total dE, accepted)."""
    delta_total = 0.0
    n_accepted = 0
    for k in range(sites.shape[0]):
        i, x = move(species, move_neighbours, sites[k], u[k], n_species)
        dE = delta_fn(species, neighbours, shell_of_column, V, i, x)
        if log_u[k] < -beta * dE:
            if is_flip:
                species[i] = x
                n_accepted += 1
            else:
                tmp = species[i]
                species[i] = species[x]
                species[x] = tmp
                if species[i] != species[x]:
                    n_accepted += 1
            delta_total += dE
    return delta_total, n_accepted
