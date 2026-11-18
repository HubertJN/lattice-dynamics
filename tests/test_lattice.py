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
    table = lattice.shell_neighbours_3d(lengths, 3, name)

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
    table = lattice.shell_neighbours_3d((5, 5, 5), 2, name)
    neighbours, shell_of_column = table.table, table.shell_of_column

    for i in range(neighbours.shape[0]):
        for k in range(neighbours.shape[1]):
            j = neighbours[i, k]
            back = {shell_of_column[kk] for kk in range(neighbours.shape[1])
                    if neighbours[j, kk] == i}
            assert shell_of_column[k] in back


def test_energy_stays_consistent_on_an_undersized_box():
    """delta_energy_swap must still agree with a full recompute when the box is too
    small, including when atoms are their own neighbours.

    A self-bond moves from V[a, a] to V[b, b] at one site and back at the other, so its
    contribution to a swap cancels; delta_energy_swap skips self-bonds for that reason.
    Without that, the running energy drifts away from the true energy.
    """
    with pytest.warns(UserWarning):
        table = lattice.shell_neighbours_3d((2, 2, 2), 4, "cubic")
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
        lattice.shell_neighbours_3d((4, 4, 4), 1, "unknown lattice")
