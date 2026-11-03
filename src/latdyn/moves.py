"""Move proposals: which site to change, and how.

Every move has the signature

    move(species, neighbours, site, u, n_species) -> (i, x)

where `site` is a uniformly random site index and `u` is a uniform random
float in [0, 1). What `x` means depends on the dynamics:

- swap moves (`any_pair`, `nearest_neighbour`) return the partner site j to exchange
  with site i. They ignore `species` and `n_species`.
- `flip` returns the new species to put on site i.
"""

from numba import njit


@njit(cache=True)
def any_pair(species, neighbours, site, u, n_species):
    """Swap `site` with a uniformly random site anywhere on the lattice."""
    return site, int(u * neighbours.shape[0])


@njit(cache=True)
def nearest_neighbour(species, neighbours, site, u, n_species):
    """Swap `site` with a uniformly random nearest neighbour (Kawasaki dynamics)."""
    return site, neighbours[site, int(u * neighbours.shape[1])]


@njit(cache=True)
def flip(species, neighbours, site, u, n_species):
    """Propose changing `site` to a uniformly random different species."""
    old = species[site]
    new = int(u * (n_species - 1))
    if new >= old:
        new += 1
    return site, new
