"""Square lattice geometry with periodic boundaries.

Knows only which site neighbours which. Knows nothing about spins or energies.

Conventions
-----------
- L x L sites, N = L**2.
- Site index of (x, y) is x * L + y, with x and y wrapped periodically.
- Neighbour order: +x, -x, +y, -y.
"""

import numpy as np


def site_index(x, y, L):
    """Return the site index of (x, y), wrapping x and y periodically.

    Parameters
    ----------
    x, y : int
        Coordinates; may be outside [0, L) and must be wrapped.
    L : int
        Linear lattice size.

    Returns
    -------
    int
    """

    x = x % L
    y = y % L

    return x*L + y

def square_neighbours(L):
    """Build the neighbour table of an L x L periodic square lattice.

    Parameters
    ----------
    L : int
        Linear lattice size. Raise ValueError if L < 2.

    Returns
    -------
    numpy.ndarray of int, shape (L**2, 4)
        Row i holds the neighbours of site i in the order +x, -x, +y, -y.
    """

    if L < 2:
        raise ValueError("L must be greater than 1 to build a valid lattice")

    table = np.empty([L**2, 4], dtype=int)
    for x in range(L):
        for y in range(L):
            i = site_index(x, y, L)
            table[i] = [
                site_index(x+1, y, L),
                site_index(x-1, y, L),
                site_index(x, y+1, L),
                site_index(x, y-1, L)
            ]

    return table
