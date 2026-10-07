"""Metropolis sweeps with swap moves.

The move and the energy-change function are passed in as jitted functions, so
either can be swapped without touching the sweep. A sweep is N proposed swaps.
Swaps conserve composition.
"""

import numpy as np
from numba import njit

from latdyn import hamiltonian


def sweep(species, neighbours, V, beta, energy, rng, move, delta_fn=hamiltonian.delta_energy_swap):
    """Run one sweep in place and return (new_energy, n_accepted).

    Parameters
    ----------
    species : numpy.ndarray of int, shape (N,)
        Configuration, modified in place.
    neighbours : numpy.ndarray of int, shape (N, z)
    V : numpy.ndarray, shape (n, n)
        Symmetric pair-energy matrix.
    beta : float
        Inverse temperature.
    energy : float
        Energy of the configuration on entry.
    rng : numpy.random.Generator
    move : jitted function
        A proposal from latdyn.moves.
    delta_fn : jitted function
        delta_fn(species, neighbours, V, i, j) -> energy change of swapping i and j.
    """
    n = species.shape[0]
    sites = rng.integers(0, n, size=n)
    u = rng.random(n)
    log_u = np.log(rng.random(n))
    delta_total, n_accepted = perform_sweep(
        species, neighbours, V, beta, sites, u, log_u, move, delta_fn
    )
    return energy + delta_total, n_accepted


@njit(cache=True)
def perform_sweep(species, neighbours, V, beta, sites, u, log_u, move, delta_fn):
    """Propose and test one swap per entry of `sites`; return (total dE, accepted)."""
    delta_total = 0.0
    n_accepted = 0
    for k in range(sites.shape[0]):
        i, j = move(neighbours, sites[k], u[k])
        dE = delta_fn(species, neighbours, V, i, j)
        if log_u[k] < -beta * dE:
            tmp = species[i]
            species[i] = species[j]
            species[j] = tmp
            delta_total += dE
            if species[i] != species[j]:
                n_accepted += 1
    return delta_total, n_accepted
