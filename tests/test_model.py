"""Tests for latdyn.model."""

import numpy as np
import pytest

from latdyn import hamiltonian, lattice, model, sweeps

TABLE = lattice.shell_neighbours_3d((3, 3, 3), 2, "cubic")
V2 = np.array([[[-1.0, 1.0], [1.0, -1.0]], [[0.3, -0.2], [-0.2, 0.1]]])  # 2 shells


def test_defaults_follow_kind():
    swap = model.Model("swap", model.nearest_neighbour, V2, TABLE)
    flip = model.Model("flip", model.flip, V2, TABLE)

    assert swap.delta_fn is hamiltonian.delta_energy_swap and not swap.is_flip
    assert flip.delta_fn is hamiltonian.delta_energy_flip and flip.is_flip


def test_attributes_come_from_the_inputs():
    mdl = model.Model("swap", model.any_pair, V2, TABLE)

    assert mdl.n_species == 2
    assert mdl.n_sites == 27
    assert mdl.V is V2
    assert mdl.neighbours is TABLE.table
    assert mdl.shell_of_column is TABLE.shell_of_column


@pytest.mark.parametrize("kind, move, V, delta_fn", [
    ("hop", model.flip, V2, None),                       # unknown kind
    ("swap", model.flip, V2, None),                      # flip move with swap dynamics
    ("flip", model.any_pair, V2, None),                  # swap move with flip dynamics
    ("flip", model.flip, V2[:, :1, :1], None),           # nothing to flip to
    ("swap", model.any_pair, V2, lambda *args: 0.0),     # delta_fn is not jitted
    ("swap", model.any_pair, V2[:1], None),              # one shell of V, two in the table
    ("swap", model.any_pair, V2[0], None),               # V has no shell axis
    ("swap", model.any_pair, np.array([[[0.0, 1.0], [2.0, 0.0]]] * 2), None),  # asymmetric
])
def test_bad_combinations_are_rejected(kind, move, V, delta_fn):
    with pytest.raises(ValueError):
        model.Model(kind, move, V, TABLE, delta_fn)


def test_move_neighbours_by_move():
    nn = model.Model("swap", model.nearest_neighbour, V2, TABLE)
    any_ = model.Model("swap", model.any_pair, V2, TABLE)

    assert nn.move_neighbours.shape == (27, TABLE.shell_sizes[0])
    assert nn.move_neighbours.flags["C_CONTIGUOUS"]
    assert np.array_equal(nn.move_neighbours, TABLE.table[:, :TABLE.shell_sizes[0]])
    assert any_.move_neighbours.shape[0] == 27


def test_sweep_rejects_site_count_mismatch():
    mdl = model.Model("swap", model.any_pair, V2, TABLE)

    with pytest.raises(ValueError):
        sweeps.metropolis(np.zeros(26, dtype=np.int8), 1.0, 0.0, np.random.default_rng(0), mdl)
