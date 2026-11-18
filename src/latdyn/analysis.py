"""Post-processing of Monte Carlo time series, one measurement per sweep."""


import numpy as np


def autocorrelation(x):
    """Return the autocorrelation function of a time series, normalised so acf[0] = 1."""
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, n=2*n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= np.arange(n, 0, -1)
    acf /= acf[0]
    return acf


def integrated_autocorrelation_time(acf, c=5):
    """Return tau_int from `autocorrelation` output, summing up to the first w >= c * tau."""
    tau = 0.5
    for w in range(1, len(acf)):
        tau += acf[w]
        if w >= c * tau:
            break
    return tau


def relaxation(x, x_eq, n_points=200):
    """Return rows (n, phi_n) of phi_n = (<x_n> - x_eq) / (<x_0> - x_eq), Sakai and
    Hukushima Eq. 18, with <.> the average over runs (rows of x) at step n.

    The steps are 0 and n_points log-spaced steps up to the last, for a log axis.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    x_avg = x.mean(axis=0)

    steps = np.geomspace(1, x.shape[1] - 1, n_points).astype(int)
    steps = np.unique(np.concatenate([[0], steps]))
    phi = (x_avg[steps] - x_eq) / (x_avg[0] - x_eq)

    return np.column_stack([steps, phi])
