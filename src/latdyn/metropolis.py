"""Single-spin-flip Metropolis dynamics.

The random number generator is always passed in; never use global random state.
Random numbers are drawn in plain Python, then the loop runs in a numba-compiled
function, so the compiled code never touches the generator.
"""

import numpy as np
from numba import njit

from latdyn import ising


def metropolis_sweep(spins, neighbours, beta, energy, rng, J=1.0, h=0.0):
    """Perform one sweep: N attempted flips at randomly chosen sites.

    Modifies `spins` in place.

    Parameters
    ----------
    spins : numpy.ndarray of int8, shape (N,)
    neighbours : numpy.ndarray of int, shape (N, z)
    beta : float
        Inverse temperature 1 / (k_B T).
    energy : float
        Energy of `spins` before the sweep.
    rng : numpy.random.Generator
    J : float
        Coupling constant.
    h : float
        External field.

    Returns
    -------
    energy : float
        Energy after the sweep.
    n_accepted : int
        Number of accepted flips.
    """
    N = spins.shape[0]
    sites = rng.integers(0, N, size=N)
    log_u = np.log(rng.random(N))
    delta_total, n_accepted = perform_metropolis_sweep(
        spins, neighbours, sites, log_u, beta, J, h
    )
    return energy + delta_total, n_accepted


@njit(cache=True)
def perform_metropolis_sweep(spins, neighbours, sites, log_u, beta, J=1.0, h=0.0):
    """Compiled inner loop of metropolis_sweep.

    Accepts a flip when log(u) < -beta * dE, which is the Metropolis rule
    u < min(1, exp(-beta * dE)) without calling exp. Moves with dE <= 0 are
    always accepted because log(u) <= 0.

    Parameters
    ----------
    spins : numpy.ndarray of int8, shape (N,)
        Modified in place.
    neighbours : numpy.ndarray of int, shape (N, z)
    sites : numpy.ndarray of int, shape (n_steps,)
        Site to attempt at each step.
    log_u : numpy.ndarray of float, shape (n_steps,)
        Log of a uniform random number for each step.
    beta, J, h : float

    Returns
    -------
    delta_total : float
        Sum of dE over accepted flips.
    n_accepted : int
    """
    delta_total = 0.0
    n_accepted = 0
    for k in range(sites.shape[0]):
        site = sites[k]
        dE = ising.delta_energy_flip(spins, neighbours, site, J, h)
        if log_u[k] < -beta * dE:
            spins[site] = -spins[site]
            delta_total += dE
            n_accepted += 1

    return delta_total, n_accepted
