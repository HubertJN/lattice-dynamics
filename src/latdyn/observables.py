"""Per-site observables measured during a run."""


def energy_per_site(energy, n_sites):
    """Return the energy per site.

    Parameters
    ----------
    energy : float
    n_sites : int

    Returns
    -------
    float
    """
    raise NotImplementedError


def abs_magnetisation_per_site(spins):
    """Return |sum of spins| / N.

    Parameters
    ----------
    spins : numpy.ndarray of int8, shape (N,)

    Returns
    -------
    float
    """
    raise NotImplementedError
