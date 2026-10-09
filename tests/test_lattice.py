"""Tests for latdyn.lattice."""

import numpy as np
import pytest

from latdyn import hamiltonian, lattice

# Textbook coordination numbers and neighbour distances, in units of the cubic lattice
# constant. These fall out of the cell and basis, so they check the geometry rather than
# restating a hardcoded table.
EXPECTED = {
    "cubic": (1, [6, 12, 8], [1.0, 2**0.5, 3**0.5]),
    "bcc": (2, [8, 6, 12], [3**0.5 / 2, 1.0, 2**0.5]),
    "fcc": (4, [12, 6, 24], [1 / 2**0.5, 1.0, 1.5**0.5]),
}


@pytest.mark.parametrize("name", list(EXPECTED), ids=list(EXPECTED))
def test_shell_structure(name):
    """Each lattice gives the right sites per cell, coordination numbers and distances,
    and a table in which no site is its own neighbour and every row is distinct."""
    n_basis, sizes, distances = EXPECTED[name]
    lengths = (5, 5, 5)
    table = lattice.shell_neighbours(lengths, 3, name)

    assert table.n_basis == n_basis
    assert table.table.shape == (n_basis * 125, sum(sizes))
    assert table.shell_sizes.tolist() == sizes
    assert np.allclose(table.shell_distances, distances)

    n_sites = table.table.shape[0]
    assert not (table.table == np.arange(n_sites)[:, None]).any()
    assert all(len(set(row)) == table.table.shape[1] for row in table.table)


@pytest.mark.parametrize("name", list(EXPECTED), ids=list(EXPECTED))
def test_neighbours_symmetric_within_each_shell(name):
    """If j is a shell-s neighbour of i then i is a shell-s neighbour of j.

    The energy halves a bond sum collected from both ends, and delta_energy_swap skips
    the i-j bond by index, so both rely on this.
    """
    table = lattice.shell_neighbours((5, 5, 5), 2, name)
    neighbours, shell_of_column = table.table, table.shell_of_column

    for i in range(neighbours.shape[0]):
        for k in range(neighbours.shape[1]):
            j = neighbours[i, k]
            back = {shell_of_column[kk] for kk in range(neighbours.shape[1])
                    if neighbours[j, kk] == i}
            assert shell_of_column[k] in back


def test_cubic_neighbours_order_unchanged():
    """cubic_neighbours still returns +x, -x, +y, -y, +z, -z, which keeps seeded runs
    from before the shell rewrite reproducible."""
    Lx, Ly, Lz = 4, 5, 6
    table = lattice.cubic_neighbours(Lx, Ly, Lz)

    for x in range(Lx):
        for y in range(Ly):
            for z in range(Lz):
                i = lattice.site_index(x, y, z, Lx, Ly, Lz)
                assert table[i].tolist() == [
                    lattice.site_index(x + 1, y, z, Lx, Ly, Lz),
                    lattice.site_index(x - 1, y, z, Lx, Ly, Lz),
                    lattice.site_index(x, y + 1, z, Lx, Ly, Lz),
                    lattice.site_index(x, y - 1, z, Lx, Ly, Lz),
                    lattice.site_index(x, y, z + 1, Lx, Ly, Lz),
                    lattice.site_index(x, y, z - 1, Lx, Ly, Lz),
                ]


def test_box_big_enough_does_not_warn():
    """A box with at least 2 * reach + 1 cells per axis reaches each neighbour once."""
    table = lattice.shell_neighbours((3, 3, 3), 3, "cubic")   # shells 1-3 reach one cell
    assert table.warning is None


@pytest.mark.parametrize(
    "lengths, n_shells, self_bonded",
    [
        ((2, 3, 3), 1, False),   # +x and -x land on the same site, but not on itself
        ((4, 4, 4), 4, False),   # shell 4 reaches two cells
        ((2, 2, 2), 4, True),    # an offset of two cells wraps onto the site itself
    ],
)
def test_undersized_box_warns_but_is_allowed(lengths, n_shells, self_bonded):
    """A box smaller than the interaction range is permitted, since a small box is often
    what you have, but it must warn: atoms then interact with periodic images of
    themselves, so some bonds are over-weighted and the Hamiltonian is not the one the
    pair energies describe."""
    with pytest.warns(UserWarning, match="smaller than the interaction range"):
        table = lattice.shell_neighbours(lengths, n_shells, "cubic")

    assert table.warning is not None
    assert table.table.shape == (np.prod(lengths), int(table.shell_sizes.sum()))

    # The message must distinguish an atom bonded to its own image from an atom merely
    # bonded twice to a neighbour, because only the former creates a self-energy.
    is_self = (table.table == np.arange(table.table.shape[0])[:, None]).any()
    assert is_self == self_bonded
    assert ("their own neighbours" in table.warning) == self_bonded


def test_energy_stays_consistent_on_an_undersized_box():
    """delta_energy_swap must still agree with a full recompute when the box is too
    small, including when atoms are their own neighbours.

    A self-bond moves from V[a, a] to V[b, b] at one site and back at the other, so its
    contribution to a swap cancels; delta_energy_swap skips self-bonds for that reason.
    Without that, the running energy drifts away from the true energy.
    """
    with pytest.warns(UserWarning):
        table = lattice.shell_neighbours((2, 2, 2), 4, "cubic")
    neighbours, shell_of_column = table.table, table.shell_of_column
    assert (neighbours == np.arange(neighbours.shape[0])[:, None]).any()

    rng = np.random.default_rng(0)
    V = rng.normal(size=(4, 2, 2))
    V = V + V.transpose(0, 2, 1)
    species = (rng.random(neighbours.shape[0]) < 0.5).astype(np.int8)

    for _ in range(100):
        i, j = int(rng.integers(species.size)), int(rng.integers(species.size))
        delta = hamiltonian.delta_energy_swap(species, neighbours, shell_of_column, V, i, j)
        before = hamiltonian.total_energy(species, neighbours, shell_of_column, V)
        species[i], species[j] = species[j], species[i]
        after = hamiltonian.total_energy(species, neighbours, shell_of_column, V)
        assert abs(delta - (after - before)) < 1e-9


def test_unknown_lattice_is_rejected():
    """An unrecognised lattice name names the ones that are available."""
    with pytest.raises(ValueError, match="unknown lattice"):
        lattice.shell_neighbours((4, 4, 4), 1, "hexagonal")
