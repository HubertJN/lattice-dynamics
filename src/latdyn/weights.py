"""Estimators of the simulated-tempering weights g_r = -ln Z(beta_r), shifted so g_0 = 0.

thermo_integrator   thermodynamic integration of <E> over beta
"""

import numpy as np
from numba import njit


@njit(cache=True)
def thermo_integrator(beta_r, energies, rung):
    """Return g_r from d(-ln Z)/d beta = <E>, integrated by the trapezoid rule:

        g_r = g_{r-1} + (beta_r - beta_{r-1}) (<E>_r + <E>_{r-1}) / 2,   g_0 = 0,

    where <E>_r is the mean of `energies` sampled on rung r, taken as 0 if there are none.
    """
    g_r = np.zeros(len(beta_r))

    for i in range(1, len(beta_r)):
        mask_i = rung == i
        mask_j = rung == i - 1
        mean_i = energies[mask_i].mean() if mask_i.sum() != 0 else 0
        mean_j = energies[mask_j].mean() if mask_j.sum() != 0 else 0

        g_r[i] = g_r[i-1] + (mean_i + mean_j) / 2 * (beta_r[i] - beta_r[i-1])

    return g_r
