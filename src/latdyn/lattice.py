"""Lattice geometry with periodic boundaries: 2D plane (square) and 3D simple cubic.

Knows only which site neighbours which. Knows nothing about spins or energies.

Conventions
-----------
- Lx x Ly x Lz sites, N = Lx * Ly * Lz. A plane lattice is the case z = 0, Lz = 1.
- Site index of (x, y, z) is (x * Ly + y) * Lz + z, each coordinate wrapped periodically
  by its own length. For a plane lattice this reduces to x * Ly + y.
- Neighbour order: +x, -x, +y, -y (plane), then +z, -z (cubic).
- Every length must be at least 2. With a length of 2, the + and - neighbours along
  that axis are the same site; energies stay consistent but neighbours are not distinct.
"""

import numpy as np


def site_index(x, y, z, Lx, Ly, Lz):
    """Return the site index of (x, y, z), wrapping each coordinate periodically.

    Parameters
    ----------
    x, y, z : int
        Coordinates; may be outside [0, L) along each axis and are wrapped.
    Lx, Ly, Lz : int
        Lattice lengths along x, y and z.

    Returns
    -------
    int
    """
    x = x % Lx
    y = y % Ly
    z = z % Lz

    return (x * Ly + y) * Lz + z


def _check_lengths(*lengths):
    """Raise ValueError if any lattice length is below 2."""
    for length in lengths:
        if length < 2:
            raise ValueError(f"Every lattice length must be at least 2, got {lengths}")


def plane_neighbours(Lx, Ly):
    """Build the neighbour table of an Lx x Ly periodic square lattice.

    Parameters
    ----------
    Lx, Ly : int
        Lengths along x and y.

    Returns
    -------
    numpy.ndarray of int, shape (Lx * Ly, 4)
        Row i holds the neighbours of site i in the order +x, -x, +y, -y.
    """
    _check_lengths(Lx, Ly)

    table = np.empty((Lx * Ly, 4), dtype=np.int64)
    for x in range(Lx):
        for y in range(Ly):
            i = site_index(x, y, 0, Lx, Ly, 1)
            table[i] = [
                site_index(x + 1, y, 0, Lx, Ly, 1),
                site_index(x - 1, y, 0, Lx, Ly, 1),
                site_index(x, y + 1, 0, Lx, Ly, 1),
                site_index(x, y - 1, 0, Lx, Ly, 1),
            ]

    return table


def cubic_neighbours(Lx, Ly, Lz):
    """Build the neighbour table of an Lx x Ly x Lz periodic simple cubic lattice.

    Parameters
    ----------
    Lx, Ly, Lz : int
        Lengths along x, y and z.

    Returns
    -------
    numpy.ndarray of int, shape (Lx * Ly * Lz, 6)
        Row i holds the neighbours of site i in the order +x, -x, +y, -y, +z, -z.
    """
    _check_lengths(Lx, Ly, Lz)

    table = np.empty((Lx * Ly * Lz, 6), dtype=np.int64)
    for x in range(Lx):
        for y in range(Ly):
            for z in range(Lz):
                i = site_index(x, y, z, Lx, Ly, Lz)
                table[i] = [
                    site_index(x + 1, y, z, Lx, Ly, Lz),
                    site_index(x - 1, y, z, Lx, Ly, Lz),
                    site_index(x, y + 1, z, Lx, Ly, Lz),
                    site_index(x, y - 1, z, Lx, Ly, Lz),
                    site_index(x, y, z + 1, Lx, Ly, Lz),
                    site_index(x, y, z - 1, Lx, Ly, Lz),
                ]

    return table
