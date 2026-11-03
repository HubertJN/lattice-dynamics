"""Per-site observables measured during a run."""

import numpy as np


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


def magnetisation(species, n_species):
    """Return the order parameter of a configuration, for any number of species.

    This is the Potts magnetisation m = (n * f_max - 1) / (n - 1), where f_max is the
    largest fraction of sites held by one species and n is the number of species. It is
    0 for a perfectly even mix and 1 when one species fills the lattice, and it is never
    negative. For two species it equals |mean of the +-1 spins|.

    Parameters
    ----------
    species : numpy.ndarray of int, shape (N,)
        Species index 0..n_species-1 on each site.
    n_species : int
        Number of species the alloy has, including any absent from `species`. At least 2.

    Returns
    -------
    float
    """
    if n_species < 2:
        raise ValueError(f"n_species must be at least 2, got {n_species}")

    f_max = np.bincount(species, minlength=n_species).max() / species.shape[0]

    return (n_species * f_max - 1) / (n_species - 1)
