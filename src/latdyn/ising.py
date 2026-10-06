"""Nearest-neighbour Ising model: E = -J * sum over bonds <ij> of s_i * s_j -h * sum over s_i.

Spins are a 1D numpy int8 array of length N with entries +1 or -1.
This is the only module that knows the energy function.
"""


def total_energy(spins, neighbours, J=1.0, h=0.0):
    """Return the total energy of a configuration.

    Slow; use it for initialisation and checks, not inside the Monte Carlo loop.
    Each bond must be counted exactly once.

    Parameters
    ----------
    spins : numpy.ndarray of int8, shape (N,)
    neighbours : numpy.ndarray of int, shape (N, 4)
    J : float
        Coupling constant.
    h : float
        External field.

    Returns
    -------
    float
    """

    energy = -J*(spins[:, None]*spins[neighbours[:, [0, 2]]]).sum() - h*spins.sum()

    return energy


def delta_energy_flip(spins, neighbours, site, J=1.0, h=0.0):
    """Return the energy change if the spin at `site` were flipped.

    Does not modify `spins`.

    Parameters
    ----------
    spins : numpy.ndarray of int8, shape (N,)
    neighbours : numpy.ndarray of int, shape (N, 4)
    site : int
    J : float
        Coupling constant.
    h : float
        External field.

    Returns
    -------
    float
    """

    delta_E = 2*spins[site]*(J*spins[neighbours[site]].sum()+h)

    return delta_E
