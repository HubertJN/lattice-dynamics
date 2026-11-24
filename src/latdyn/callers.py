"""Run loops that call the sweeps in `latdyn.sweeps` and collect their results.

wang_landau   density of states by Wang-Landau, halving log f until it reaches log_f_fin
"""

import warnings

import numpy as np
from tqdm.auto import tqdm

from latdyn import sweeps


def wang_landau(species, energy, rng, model, e_min, bin_width, n_bins, log_f0=1.0,
                log_f_fin=1e-5, flat=0.8, check_every=100, max_sweeps=10**8, progress=True):
    """Estimate ln g(E), the log density of states, by Wang-Landau.

    Returns (ln_g, sweeps, log_f): ln_g on bins centred on e_min + b * bin_width, and the
    sweep count and new log f at each halving. Every `check_every` sweeps the histogram is
    tested for flatness over every bin visited so far (smallest count above `flat` times
    the mean); if flat it is reset and log f halves. Stops when log f falls below log_f_fin,
    or warns and stops after max_sweeps. ln_g is fixed up to a constant, shifted so its
    smallest entry is 0, and is -inf on bins never visited. `species` is changed in place.

    Wang and Landau, Phys. Rev. Lett. 86, 2050 (2001).
    """
    ln_g = np.zeros(n_bins)
    hist = np.zeros(n_bins, dtype=np.int64)
    seen = np.zeros(n_bins, dtype=bool)
    log_f = log_f0

    halving_sweeps, halving_log_f = [], []
    n_sweeps = 0
    with tqdm(disable=not progress, postfix={"log_f": log_f}) as bar:
        while log_f > log_f_fin and n_sweeps < max_sweeps:
            energy, _ = sweeps.wang_landau(
                species, energy, rng, model, ln_g, hist, log_f, e_min, bin_width
            )
            n_sweeps += 1
            bar.update()

            if n_sweeps % check_every == 0:
                seen |= hist > 0
                if hist[seen].min() > flat * hist[seen].mean():
                    hist[:] = 0
                    log_f /= 2.0
                    halving_sweeps.append(n_sweeps)
                    halving_log_f.append(log_f)
                    bar.set_postfix(log_f=log_f)

    if log_f > log_f_fin:
        warnings.warn(f"stopped after {max_sweeps} sweeps with log f = {log_f}, above "
                      f"log_f_fin = {log_f_fin}", stacklevel=2)

    seen |= hist > 0
    ln_g[seen] -= ln_g[seen].min()
    ln_g[~seen] = -np.inf
    return ln_g, np.array(halving_sweeps), np.array(halving_log_f)
