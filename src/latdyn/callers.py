"""Run loops that call the sweeps in `latdyn.sweeps` and collect their results.

metropolis        Metropolis trajectory at one beta, one sample per sweep
tempering         simulated-tempering trajectory, one sample per step
lifted_tempering  lifted simulated-tempering trajectory, one sample per step
wang_landau       density of states by Wang-Landau, halving log f until it reaches log_f_fin

The trajectories are DataFrames with an `energy` column and one column per entry of
`observables`, a dict of name -> function(species) -> number evaluated at each sample.
"""

import warnings

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from latdyn import sweeps, weights


def _sample_columns(n_samples, observables):
    """Return an empty energy array and an empty list per observable. Lists let pandas
    keep each observable's own type, such as int for a magnetisation."""
    columns = {"energy": np.empty(n_samples, dtype=float)}
    for name in observables:
        columns[name] = []
    return columns


def _record(columns, t, energy, species, observables):
    """Store sample t: the energy and every observable of `species`."""
    columns["energy"][t] = energy
    for name, fn in observables.items():
        columns[name].append(fn(species))


def metropolis(species, energy, rng, model, beta, n_burn, n_samples, observables=None,
               progress=True):
    """Return a Metropolis trajectory at `beta`, one sample per sweep after n_burn sweeps.
    `species` is changed in place."""
    observables = observables or {}
    columns = _sample_columns(n_samples, observables)

    for i in tqdm(range(n_burn + n_samples), disable=not progress):
        energy, _ = sweeps.metropolis(species, beta, energy, rng, model)
        if i >= n_burn:
            _record(columns, i - n_burn, energy, species, observables)

    return pd.DataFrame(columns)


def tempering(species, energy, rng, model, beta_r, g_r, n_burn, n_samples, rate=10, r0=None,
              observables=None, progress=True):
    """Return a simulated-tempering trajectory, one sample per step of `rate` sweeps.

    `rung` is the rung the step's sweeps ran at, so each sample belongs to that beta. The
    run starts on rung `r0`, or the coldest rung (largest beta) if it is None. `species`
    is changed in place.
    """
    observables = observables or {}
    columns = _sample_columns(n_samples, observables)
    rung = np.empty(n_samples, dtype=np.int64)
    r = int(np.argmax(beta_r)) if r0 is None else r0

    for i in tqdm(range(n_burn + n_samples), disable=not progress):
        r_swept = r
        step_energies, r, _ = sweeps.reversible_tempering(
            species, energy, rng, model, r, beta_r, g_r, rate
        )
        energy = step_energies[-1]
        if i >= n_burn:
            t = i - n_burn
            _record(columns, t, energy, species, observables)
            rung[t] = r_swept

    return pd.DataFrame(columns | {"rung": rung})


def lifted_tempering(species, energy, rng, model, beta_r, g_r=None, n_burn=1000,
                     n_samples=10000, rate=10, delta=0.1, n_attempts=1, r0=None,
                     observables=None, progress=True):
    """Return a lifted (nonreversible) simulated-tempering trajectory, one sample per step.

    `rung` and `epsilon` are the rung and direction the step's sweeps ran with. The run
    starts on rung `r0`, or the coldest rung (largest beta) if it is None. If `g_r` is None
    it is first estimated by `weights.wl_convergence` on a copy of `species`, with the same
    rng, delta, rate and n_attempts. `species` is changed in place.
    """
    if g_r is None:
        g_r, _, _, _ = weights.wl_convergence(
            species.copy(), energy, rng, model, beta_r, delta, rate=rate,
            n_attempts=n_attempts
        )
    observables = observables or {}
    columns = _sample_columns(n_samples, observables)
    rung = np.empty(n_samples, dtype=np.int64)
    epsilon = np.empty(n_samples, dtype=np.int64)
    r = int(np.argmax(beta_r)) if r0 is None else r0
    eps = int(rng.choice([-1, 1]))

    for i in tqdm(range(n_burn + n_samples), disable=not progress):
        r_swept, eps_swept = r, eps
        step_energies, r, eps, _, _ = sweeps.nonreversible_tempering(
            species, energy, rng, model, r, eps, beta_r, g_r, delta, rate, n_attempts
        )
        energy = step_energies[-1]
        if i >= n_burn:
            t = i - n_burn
            _record(columns, t, energy, species, observables)
            rung[t], epsilon[t] = r_swept, eps_swept

    return pd.DataFrame(columns | {"rung": rung, "epsilon": epsilon})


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
