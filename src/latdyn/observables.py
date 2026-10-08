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
    return energy / n_sites

