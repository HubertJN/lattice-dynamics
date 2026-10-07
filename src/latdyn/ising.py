"""Nearest-neighbour Ising model: E = -J * sum over bonds <ij> of s_i * s_j - h * sum over i of s_i.

Spins are a 1D numpy int8 array of length N with entries +1 or -1.
This is the only module that knows the energy function.

Both functions are compiled with numba, so they use explicit loops and
float accumulators rather than small temporary arrays.
"""

from numba import njit


@njit(cache=True)
def total_energy(spins, neighbours, J=1.0, h=0.0):
    """Return the total energy of a configuration.

    Slow; use it for initialisation and checks, not inside the Monte Carlo loop.
    Sums over every neighbour of every site, which counts each bond twice,
    then halves the bond sum. Works for any symmetric neighbour table.

    Parameters
    ----------
    spins : numpy.ndarray of int8, shape (N,)
    neighbours : numpy.ndarray of int, shape (N, z)
    J : float
        Coupling constant.
    h : float
        External field.

    Returns
    -------
    float
    """
    bond_sum = 0.0
    spin_sum = 0.0
    for i in range(neighbours.shape[0]):
        s_i = spins[i]
        for k in range(neighbours.shape[1]):
            bond_sum += s_i * spins[neighbours[i, k]]
        spin_sum += s_i

    return -J * 0.5 * bond_sum - h * spin_sum


@njit(cache=True)
def delta_energy_flip(spins, neighbours, site, J=1.0, h=0.0):
    """Return the energy change if the spin at `site` were flipped.

    Does not modify `spins`. Uses dE = 2 * s_i * (J * sum_j s_j + h).

    Parameters
    ----------
    spins : numpy.ndarray of int8, shape (N,)
    neighbours : numpy.ndarray of int, shape (N, z)
    site : int
    J : float
        Coupling constant.
    h : float
        External field.

    Returns
    -------
    float
    """
    neighbour_sum = 0.0
    for k in range(neighbours.shape[1]):
        neighbour_sum += spins[neighbours[site, k]]

    return 2.0 * spins[site] * (J * neighbour_sum + h)


def acceptance_table(beta, J=1.0):
    """Precompute Metropolis acceptance probabilities for one temperature.

    On the square lattice the flip energy change can only take a small set of
    values, so min(1, exp(-beta * dE)) can be looked up rather than recomputed.

    Parameters
    ----------
    beta : float
        Inverse temperature 1 / (k_B T).
    J : float

    Returns
    -------
    Your choice of lookup structure (e.g. dict or array) mapping dE to probability.
    """

    raise NotImplementedError
