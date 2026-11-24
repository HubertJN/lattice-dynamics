"""Estimators of the simulated-tempering weights g_r = -ln Z(beta_r), shifted so g_0 = 0.

thermo_integrator   thermodynamic integration of <E> over beta
wl_convergence      Wang-Landau feedback on lifted tempering
"""

import numpy as np
from numba import njit

from latdyn import sweeps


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


def wl_convergence(species, energy, rng, model, beta_r, delta, log_f0=1.0, log_f_fin=1e-5,
                   flat=0.8, min_visits=32, rate=1, n_attempts=1, record_every=1000, r=None,
                   max_steps=10**8, one_over_t=False, all_visited=False):
    """Estimate g_r by Wang-Landau feedback on lifted tempering.

    Returns (g_r, steps, log_f, g_history), recorded every `record_every` steps, at each
    halving and at the last step. Each rung reached lowers its g_r by log f; log f halves
    when the visit histogram is flat. Stops at log_f_fin or max_steps. `species` is changed
    in place.

    With `one_over_t`, once log f falls below R / t, where t is the number of rung moves so
    far, it is set to R / t after every move and the histogram is no longer checked. The
    error then keeps falling instead of freezing, and the cost is fixed: R / log_f_fin
    moves, or max_steps.

    With `all_visited`, log f halves as soon as every rung has been visited since the last
    halving (Belardinelli and Pereyra's rule) instead of at a flat histogram; `flat` and
    `min_visits` are then ignored.

    Nishikawa and Hukushima, arXiv:2610.08598; 1/t: Belardinelli and Pereyra, J. Chem.
    Phys. 127, 184105 (2007).
    """
    R = len(beta_r)
    g_r = np.zeros(R)
    visits = np.zeros(R, dtype=np.int64)
    log_f = log_f0
    r = int(rng.integers(R)) if r is None else r
    eps = int(rng.choice([-1, 1]))
    n_moves = 0
    in_one_over_t = False

    steps, log_fs, g_history = [], [], []
    step = 0
    while log_f > log_f_fin and step < max_steps:
        step_energies, r, eps, _, rungs = sweeps.nonreversible_tempering(
            species, energy, rng, model, r, eps, beta_r, g_r, delta, rate, n_attempts
        )
        energy = step_energies[-1]
        step += 1

        halved = False
        for r_k in rungs:
            # Wang-Landau update on each rung reached: lower its weight, count the visit.
            g_r[r_k] -= log_f
            visits[r_k] += 1
            n_moves += 1

            if in_one_over_t:
                log_f = R / n_moves
                continue
            if all_visited:
                ready = min(visits) > 0
            else:
                ready = min(visits) > min_visits and min(visits) / (visits.sum() / R) > flat
            if ready:
                visits[:] = 0
                log_f /= 2.0
                g_r -= max(g_r)
                halved = True
                if one_over_t and log_f < R / n_moves:
                    in_one_over_t = True
                    log_f = R / n_moves

        if halved or step % record_every == 0:
            steps.append(step)
            log_fs.append(log_f)
            g_history.append(g_r - g_r[0])

    if not steps or steps[-1] != step:
        steps.append(step)
        log_fs.append(log_f)
        g_history.append(g_r - g_r[0])

    return g_r - g_r[0], np.array(steps), np.array(log_fs), np.array(g_history)
