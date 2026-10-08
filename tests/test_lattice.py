"""Tests for latdyn.lattice."""

import numpy as np
import pytest

from latdyn import lattice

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


def test_box_too_small_is_rejected():
    """A box smaller than twice the interaction reach would let one neighbour be reached
    by two offsets, double counting that bond, so it must raise."""
    lattice.shell_neighbours((3, 3, 3), 3, "cubic")        # shells 1-3 reach one cell
    with pytest.raises(ValueError, match="too small"):
        lattice.shell_neighbours((2, 3, 3), 1, "cubic")
    with pytest.raises(ValueError, match="too small"):
        lattice.shell_neighbours((4, 4, 4), 4, "cubic")    # shell 4 reaches two cells


def test_unknown_lattice_is_rejected():
    """An unrecognised lattice name names the ones that are available."""
    with pytest.raises(ValueError, match="unknown lattice"):
        lattice.shell_neighbours((4, 4, 4), 1, "hexagonal")
