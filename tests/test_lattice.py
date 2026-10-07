"""Tests for latdyn.lattice."""

from latdyn import lattice


def test_neighbours_distinct():
    """Each site of an L x L lattice has z distinct neighbours, none of them itself."""
    L = 4
    table = lattice.square_neighbours(L)
    z = table.shape[1]
    for i, neighbours in enumerate(table):
        assert len(set(neighbours)) == z
        assert i not in neighbours


def test_neighbours_symmetric():
    """If j is a neighbour of i, then i is a neighbour of j."""
    L = 4
    table = lattice.square_neighbours(L)
    for i, neighbours in enumerate(table):
        for neighbour in neighbours:
            assert i in table[neighbour]
