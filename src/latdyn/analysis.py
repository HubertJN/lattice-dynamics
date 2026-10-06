"""Post-processing of Monte Carlo time series.

All functions take 1D numpy arrays of measurements taken once per sweep.
"""


def autocorrelation(x):
    """Return the normalised autocorrelation function of a time series.

    Parameters
    ----------
    x : numpy.ndarray, shape (n,)

    Returns
    -------
    numpy.ndarray, shape (n,)
        acf[0] == 1.
    """
    raise NotImplementedError


def integrated_autocorrelation_time(acf, c=5):
    """Return tau_int using a self-consistent window (stop at the first w >= c * tau).

    Parameters
    ----------
    acf : numpy.ndarray
        Output of autocorrelation().
    c : float
        Window constant.

    Returns
    -------
    float
    """
    raise NotImplementedError


def blocking_error(x, n_blocks=20):
    """Return the standard error of the mean of correlated data by blocking.

    Parameters
    ----------
    x : numpy.ndarray, shape (n,)
    n_blocks : int

    Returns
    -------
    float
    """
    raise NotImplementedError


def binder_cumulant(m):
    """Return U4 = 1 - <m^4> / (3 <m^2>^2).

    Parameters
    ----------
    m : numpy.ndarray
        Magnetisation per site, one value per sweep.

    Returns
    -------
    float
    """
    raise NotImplementedError


def heat_capacity_per_site(e, beta, n_sites):
    """Return C_V per site = beta^2 * N * Var(e), with e the energy per site.

    Parameters
    ----------
    e : numpy.ndarray
        Energy per site, one value per sweep.
    beta : float
    n_sites : int

    Returns
    -------
    float
    """
    raise NotImplementedError
