"""Tests for latdyn.lattice. Fill in each test; it fails until you do."""

from latdyn import lattice


def test_neighbours_distinct():
    """For L = 4, each site has 4 distinct neighbours, none of them itself."""
    table = lattice.square_neighbours(4)
    for i, neigbhours in enumerate(table):
        for neighbour in neigbhours:
            assert i != neighbour


def test_neighbours_symmetric():
    """If j is a neighbour of i, then i is a neighbour of j."""
    table = lattice.square_neighbours(4)
    for i, neigbhours in enumerate(table):
            for neighbour in neigbhours:
                assert i in table[neighbour]
