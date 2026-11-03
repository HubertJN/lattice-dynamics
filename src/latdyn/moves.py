"""Move proposals: which pair of sites to swap.

Every move has the signature

    move(neighbours, site, u) -> (i, j)

where `site` is a uniformly random site index and `u` is a uniform random
float in [0, 1). The move turns these into the pair of sites to exchange.

The exception is `flip`, which changes one site and so takes `species` and `n_species`
instead and returns (site, new species).
"""

from numba import njit


@njit(cache=True)
def any_pair(neighbours, site, u):
    """Swap `site` with a uniformly random site anywhere on the lattice."""
    return site, int(u * neighbours.shape[0])


@njit(cache=True)
def nearest_neighbour(neighbours, site, u):
    """Swap `site` with a uniformly random nearest neighbour (Kawasaki dynamics)."""
    return site, neighbours[site, int(u * neighbours.shape[1])]


@njit(cache=True)
def flip(species, site, u, n_species):
    """Propose changing `site` to a uniformly random different species."""
    old = species[site]
    new = int(u * (n_species -1))
    if new >= old:
        new += 1
    return site, new