"""Metropolis sweeps.

The move and the energy-change function are passed in as jitted functions, so
either can be swapped without touching the sweep. A sweep is N proposed moves: swaps of
two sites (Kawasaki dynamics), or changes of one site to another species (flip dynamics).
"""

import numpy as np
from numba import njit

from latdyn import hamiltonian


def sweep(species, neighbours, shell_of_column, V, beta, energy, rng, move,
          move_neighbours=None, delta_fn=None, dynamics="swap"):
    """Run one sweep in place and return (new_energy, n_accepted).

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
    move : jitted function
        A proposal from latdyn.moves.
    move_neighbours : numpy.ndarray of int, shape (N, z_move), optional
        The table the proposal samples from, defaulting to `neighbours`. Kawasaki
        dynamics passes the nearest-neighbour shell alone, as a contiguous array.
    delta_fn : jitted function, optional
        delta_fn(species, neighbours, shell_of_column, V, i, x) -> energy change of the
        proposal, where x is the partner site for a swap or the new species for a flip.
        Defaults to the delta of `dynamics`.
    dynamics : {"swap", "flip"}
        "swap" exchanges the species on two sites and conserves composition. "flip"
        changes the species on one site and needs a flip move from latdyn.moves.
    """
    if dynamics == "swap":
        is_flip = False
        if delta_fn is None:
            delta_fn = hamiltonian.delta_energy_swap
    elif dynamics == "flip":
        is_flip = True
        if delta_fn is None:
            delta_fn = hamiltonian.delta_energy_flip
    else:
        raise ValueError(f"dynamics must be 'swap' or 'flip', got {dynamics!r}")

    n_species = V.shape[1]
    if is_flip and n_species < 2:
        raise ValueError("flip dynamics needs at least 2 species")

    if move_neighbours is None:
        move_neighbours = neighbours

    n = species.shape[0]
    sites = rng.integers(0, n, size=n)
    u = rng.random(n)
    log_u = np.log(rng.random(n))
    delta_total, n_accepted = perform_sweep(
        species, neighbours, shell_of_column, V, beta, sites, u, log_u, move,
        move_neighbours, delta_fn, n_species, is_flip
    )
    return energy + delta_total, n_accepted


@njit(cache=True)
def perform_sweep(species, neighbours, shell_of_column, V, beta, sites, u, log_u, move,
                  move_neighbours, delta_fn, n_species, is_flip):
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
