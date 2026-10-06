"""Single-spin-flip Metropolis dynamics.

The random number generator is always passed in; never use global random state.
"""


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


def metropolis_sweep(spins, neighbours, beta, energy, rng, J=1.0):
    """Perform one sweep: N attempted flips at randomly chosen sites.

    Modifies `spins` in place.

    Parameters
    ----------
    spins : numpy.ndarray of int8, shape (N,)
    neighbours : numpy.ndarray of int, shape (N, 4)
    beta : float
    energy : float
        Energy of `spins` before the sweep.
    rng : numpy.random.Generator
    J : float

    Returns
    -------
    energy : float
        Energy after the sweep.
    n_accepted : int
        Number of accepted flips.
    """
    raise NotImplementedError
