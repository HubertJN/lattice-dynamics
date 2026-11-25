"""Production Wang-Landau with parallel walkers that share their statistics.

All energies these functions return are per site (meV / site). The `energy` they take is
the running total energy of `species`, as everywhere else in latdyn.

beta_ladder   geometric ladder of betas between T_max and T_min in kelvin
bin_width     bin width from the range and n_bins, capped in units of k T_min
wang_landau   the whole pipeline: annealing pre-stage, Wang-Landau, flat-histogram samples
"""

import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from tqdm.auto import tqdm

from latdyn import callers, sweeps, units, weights


def beta_ladder(t_min, t_max, n_rungs):
    """Return n_rungs betas in 1/meV, geometric from T_max (first, hottest) to T_min."""
    if not 0 < t_min < t_max:
        raise ValueError(f"need 0 < t_min < t_max, got t_min = {t_min}, t_max = {t_max}")
    if n_rungs < 2:
        raise ValueError(f"the ladder needs at least 2 rungs, got {n_rungs}")

    return np.geomspace(units.beta_from_kelvin(t_max), units.beta_from_kelvin(t_min), n_rungs)


def bin_width(e_min, e_max, n_bins, beta_max, n_sites, cap=5.0):
    """Return the bin width per site: (e_max - e_min) / n_bins, capped so a bin spans at
    most `cap` k T_min. Across a wider bin ln g changes so much that the walker drifts to
    the bin's upper edge and stops reaching low energies."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be at least 1, got {n_bins}")
    return min((e_max - e_min) / n_bins, cap / (beta_max * n_sites))


# Worker side. Each worker process holds the model, sent once when the pool starts.

_MODEL = None


def _init_worker(model):
    global _MODEL
    _MODEL = model


def _anneal(species, energy, rng, beta_r, n_burn, n_samples):
    trajectory = callers.annealing(species, energy, rng, _MODEL, beta_r, n_burn, n_samples,
                                   progress=False)
    return species, trajectory["energy"].iloc[-1], rng, trajectory


def _wang_landau_chunk(species, energy, rng, ln_g, log_f, e_low, width, n_sweeps):
    """Run n_sweeps Wang-Landau sweeps on this walker's copy of ln_g; return the walker's
    state and its visit histogram."""
    hist = np.zeros(len(ln_g), dtype=np.int64)
    for _ in range(n_sweeps):
        energy, _ = sweeps.wang_landau(species, energy, rng, _MODEL, ln_g, hist, log_f,
                                       e_low, width)
    return species, energy, rng, hist


def _sample(species, energy, rng, e_low, width, ln_g, n_burn, n_samples, observables):
    return callers.wang_landau_sampler(species, energy, rng, _MODEL, e_low, width, len(ln_g),
                                       ln_g=ln_g, n_burn=n_burn, n_samples=n_samples,
                                       observables=observables, progress=False)


def _run_all(pool, fn, walkers, *args):
    """Call fn(*walker, *args) for every walker in the pool; return the results in order."""
    futures = [pool.submit(fn, *walker, *args) for walker in walkers]
    return [future.result() for future in futures]


# Parent side.

def _shared_wang_landau(pool, walkers, n_sites, e_low, width, n_bins, wl_sweeps, chunk,
                        progress):
    """Wang-Landau with one ln g shared by all walkers: all-visited phase 1, then 1/t.

    Every `chunk` sweeps the walkers' histograms are summed, ln g is raised by log f times
    the sum, and the halving and 1/t rules are applied to the combined statistics, with t
    counting every walker's moves. Returns (ln_g, walkers, in_one_over_t, log_f).
    """
    ln_g = np.zeros(n_bins)
    stage_hist = np.zeros(n_bins, dtype=np.int64)
    seen = np.zeros(n_bins, dtype=bool)
    log_f, n_moves, in_one_over_t = 1.0, 0, False

    with tqdm(total=wl_sweeps, disable=not progress, desc="Wang-Landau",
              postfix={"log_f": log_f}) as bar:
        for done in range(0, wl_sweeps, chunk):
            n_sweeps = min(chunk, wl_sweeps - done)
            results = _run_all(pool, _wang_landau_chunk, walkers, ln_g, log_f, e_low * n_sites,
                               width * n_sites, n_sweeps)
            walkers = [result[:3] for result in results]
            hist = sum(result[3] for result in results)
            ln_g += log_f * hist
            stage_hist += hist
            n_moves += len(walkers) * n_sweeps * n_sites

            if in_one_over_t:
                seen |= stage_hist > 0
                log_f = seen.sum() / n_moves
            else:
                # Halve once every bin known at the previous check has been visited.
                ready = seen.any() and stage_hist[seen].min() > 0
                seen |= stage_hist > 0
                if ready:
                    stage_hist[:] = 0
                    log_f /= 2.0
                    if log_f < seen.sum() / n_moves:
                        in_one_over_t = True
                        log_f = seen.sum() / n_moves
            bar.update(n_sweeps)
            bar.set_postfix(log_f=log_f)

    seen |= stage_hist > 0
    ln_g[seen] -= ln_g[seen].min()
    ln_g[~seen] = -np.inf
    return ln_g, walkers, in_one_over_t, log_f


def _ln_z(ln_g, centres, beta, n_sites):
    """Return ln Z(beta) = ln sum_e g(e) exp(-beta N e) over the visited bins."""
    seen = np.isfinite(ln_g)
    return logsumexp(ln_g[seen] - beta * n_sites * centres[seen])


def wang_landau(species, energy, rng, model, t_min, t_max, n_rungs, n_bins, n_walkers=1,
                n_workers=None, wl_sweeps=300_000, chunk=100, cap=5.0, n_anneal_burn=200,
                n_anneal_samples=500, n_sigma=3.0, n_burn=1000, n_samples=10_000, margin=2,
                observables=None, progress=True):
    """Run production Wang-Landau between T_min and T_max (kelvin) with n_walkers walkers
    in parallel processes; return a dict.

    1. Every walker anneals down a ladder of n_rungs. Pooled: e_min is the lowest energy
       seen, e_max the hottest rung's mean plus n_sigma standard deviations, and g_r the
       thermodynamic integral of the per-rung <E>.
    2. `bin_width` gives the width for n_bins bins; bins start `margin` bins below e_min.
    3. Wang-Landau with one shared ln g for wl_sweeps sweeps per walker, merged every
       `chunk` sweeps (all-visited phase 1, then 1/t over all walkers' moves).
    4. Every walker takes n_samples flat-histogram samples with the final ln g fixed.

    The dict holds beta_r, g_r, g_r_dos (g_r from ln g, a consistency check), e_min, e_max,
    bin_width, centres, ln_g, samples and pre_stage, with energies per site; samples and
    pre_stage have a `walker` column. Reweight the samples to any beta with
    exp(-beta N e + ln_g). Each walker starts from a copy of `species`, which is not
    changed. `observables` must be importable functions, not ones defined in a notebook.
    """
    n = model.n_sites
    beta_r = beta_ladder(t_min, t_max, n_rungs)
    walkers = [(species.copy(), energy, walker_rng) for walker_rng in rng.spawn(n_walkers)]

    with ProcessPoolExecutor(max_workers=n_workers or min(n_walkers, 64),
                             initializer=_init_worker, initargs=(model,)) as pool:
        # 1. Annealing.
        results = _run_all(pool, _anneal, walkers, beta_r, n_anneal_burn, n_anneal_samples)
        walkers = [result[:3] for result in results]
        pre_stage = pd.concat([result[3].assign(walker=k) for k, result in enumerate(results)],
                              ignore_index=True)
        g_r = weights.thermo_integrator(beta_r, pre_stage["energy"].to_numpy(),
                                        pre_stage["rung"].to_numpy())
        pre_stage["energy"] /= n
        hottest = pre_stage["energy"][pre_stage["rung"] == 0]
        e_min = pre_stage["energy"].min()
        e_max = hottest.mean() + n_sigma * hottest.std()

        # 2. Bins.
        width = bin_width(e_min, e_max, n_bins, beta_r[-1], n, cap)
        e_low = e_min - margin * width
        n_bins_total = int(np.ceil((e_max - e_low) / width)) + 1
        centres = e_low + width * np.arange(n_bins_total)
        if any(walker[1] / n > centres[-1] for walker in walkers):
            raise RuntimeError(f"a walker ended the anneal above e_max = {e_max}")

        # 3. Wang-Landau with shared ln g.
        ln_g, walkers, in_one_over_t, log_f = _shared_wang_landau(
            pool, walkers, n, e_low, width, n_bins_total, wl_sweeps, chunk, progress
        )
        if not in_one_over_t:
            warnings.warn(f"Wang-Landau never reached the 1/t phase (log f = {log_f:.3g}); "
                          f"raise wl_sweeps or n_walkers", stacklevel=2)
        if np.isfinite(ln_g[0]):
            warnings.warn("Wang-Landau reached the lowest bin: states below e_min are "
                          "probably cut off; raise `margin` or lower T_min", stacklevel=2)

        # 4. Flat-histogram samples.
        results = _run_all(pool, _sample, walkers, e_low * n, width * n, ln_g, n_burn,
                           n_samples, observables)
    samples = pd.concat([result.assign(walker=k) for k, result in enumerate(results)],
                        ignore_index=True)
    samples["energy"] /= n

    ln_z = np.array([_ln_z(ln_g, centres, beta, n) for beta in beta_r])
    g_r_dos = -(ln_z - ln_z[0])

    return {"beta_r": beta_r, "g_r": g_r, "g_r_dos": g_r_dos, "e_min": e_min,
            "e_max": e_max, "bin_width": width, "centres": centres, "ln_g": ln_g,
            "samples": samples, "pre_stage": pre_stage}
