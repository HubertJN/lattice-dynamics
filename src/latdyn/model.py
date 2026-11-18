"""Model: the energy data and the dynamics of a simulation, checked to fit together.

A `Model` bundles everything a sweep needs that stays fixed during a run: the geometry
(neighbour table), the pair energies V, the kind of move ("swap" or "flip"), the proposal
function, and the function giving the energy change of a proposal from
`latdyn.hamiltonian`. Building one rejects combinations that make no sense, so a mismatch
fails here with a clear message rather than as a numba typing error, or silently wrong
physics, inside a sweep. Things that change during a run, namely the configuration, its
energy, the temperature and the random generator, are not part of it and are passed to
each sweep.

The object is plain Python and never enters jitted code. A sweep reads its attributes and
passes the arrays and jitted functions on.

Move proposals
--------------
Every proposal has the signature

    move(species, neighbours, site, u, n_species) -> (i, x)

where `site` is a uniformly random site index and `u` is a uniform random float in
[0, 1). What `x` means depends on the kind:

- swap moves (`any_pair`, `nearest_neighbour`) return the partner site j to exchange with
  site i. They ignore `species` and `n_species`.
- `flip` returns the new species to put on site i.
"""

import numpy as np
from numba import njit

from latdyn import hamiltonian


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


# Kind -> proposals that produce that kind of move.
MOVES_OF_KIND = {
    "swap": (any_pair, nearest_neighbour),
    "flip": (flip,),
}

# Kind -> energy-change function used when none is given.
DEFAULT_DELTA = {
    "swap": hamiltonian.delta_energy_swap,
    "flip": hamiltonian.delta_energy_flip,
}


class Model:
    """Geometry, pair energies and dynamics of a simulation, checked to fit together.

    Parameters
    ----------
    kind : {"swap", "flip"}
        "swap" exchanges the species on two sites and conserves composition. "flip"
        changes the species on one site and does not.
    move : jitted function
        One of the proposals in this module that produces this kind of move.
    V : numpy.ndarray, shape (n_shells, n, n)
        Symmetric pair-energy matrix per shell.
    shell_table : latdyn.lattice.ShellTable
        The geometry. Its shells must be the ones `V` describes.
    delta_fn : jitted function, optional
        delta_fn(species, neighbours, shell_of_column, V, i, x) -> energy change of the
        proposal. Defaults to the delta of `kind` in latdyn.hamiltonian.

    Attributes
    ----------
    kind, move, delta_fn, V
        As given, with `delta_fn` resolved to its default.
    neighbours : numpy.ndarray of int, shape (N, z)
        Every shell the energy accounts for.
    shell_of_column : numpy.ndarray of int, shape (z,)
        Shell index of each column of `neighbours`.
    n_species : int
        Number of species, `V.shape[1]`.
    move_neighbours : numpy.ndarray of int, shape (N, z_move)
        The table the proposal samples from. `nearest_neighbour` swaps touching atoms, so
        it gets the first shell alone even when the energy accounts for further ones, as a
        contiguous copy. The other moves only read the number of sites from it, and get the
        whole table.

    Raises
    ------
    ValueError
        If `kind` is unknown, `move` does not belong to `kind`, `V` is not a stack of
        square symmetric matrices with one per shell of `shell_table`, a flip is asked of
        fewer than 2 species, or `delta_fn` is not a jitted function.
    """

    def __init__(self, kind, move, V, shell_table, delta_fn=None):
        if kind not in MOVES_OF_KIND:
            raise ValueError(f"kind must be one of {tuple(MOVES_OF_KIND)}, got {kind!r}")

        if move not in MOVES_OF_KIND[kind]:
            names = [m.__name__ for m in MOVES_OF_KIND[kind]]
            raise ValueError(
                f"{kind} dynamics needs one of the moves {names}, got "
                f"{getattr(move, '__name__', move)!r}"
            )

        if V.ndim != 3 or V.shape[1] != V.shape[2]:
            raise ValueError(f"V must have shape (n_shells, n, n), got {V.shape}")

        n_shells = shell_table.shell_sizes.size
        if V.shape[0] != n_shells:
            raise ValueError(f"V has {V.shape[0]} shells but shell_table has {n_shells}")

        if not np.allclose(V, V.transpose(0, 2, 1)):
            raise ValueError("V must be symmetric in its last two axes")

        n_species = V.shape[1]
        if kind == "flip" and n_species < 2:
            raise ValueError("flip dynamics needs at least 2 species")

        if delta_fn is None:
            delta_fn = DEFAULT_DELTA[kind]
        elif not hasattr(delta_fn, "py_func"):
            raise ValueError("delta_fn must be a numba @njit function")

        self.kind = kind
        self.move = move
        self.delta_fn = delta_fn
        self.V = V
        self.n_species = n_species
        self.neighbours = shell_table.table
        self.shell_of_column = shell_table.shell_of_column

        table = shell_table.table
        if move is nearest_neighbour:
            table = np.ascontiguousarray(table[:, :shell_table.shell_sizes[0]])
        self.move_neighbours = table

    @property
    def is_flip(self):
        """True for flip dynamics, False for swap."""
        return self.kind == "flip"

    @property
    def n_sites(self):
        """Number of lattice sites."""
        return self.neighbours.shape[0]
