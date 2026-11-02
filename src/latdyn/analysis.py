"""Post-processing of Monte Carlo time series.

All functions take 1D numpy arrays of measurements taken once per sweep.
"""


import numpy as np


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
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, n=2*n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= np.arange(n, 0, -1)
    acf /= acf[0]
    return acf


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
    tau = 0.5
    for w in range(1, len(acf)):
        tau += acf[w]
        if w >= c * tau:
            break
    return tau
