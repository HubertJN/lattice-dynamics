"""Sweep algorithms over a `latdyn.model.Model`. A sweep is N proposed moves.

metropolis              accept each move with probability min(1, exp(-beta dE))
reversible_tempering    Metropolis sweeps with moves along a ladder of temperatures
nonreversible_tempering the same with a direction variable that breaks detailed balance
"""

import numpy as np
from numba import njit


def metropolis(species, beta, energy, rng, model):
    """Run one Metropolis sweep on `species` in place; return (new_energy, n_accepted)."""
    if model.n_sites != species.shape[0]:
        raise ValueError(
            f"model was built for {model.n_sites} sites but species has {species.shape[0]}"
        )

    n = species.shape[0]
    sites = rng.integers(0, n, size=n)
    u = rng.random(n)
    log_u = np.log(rng.random(n))
    delta_total, n_accepted = metropolis_kernel(
        species, model.neighbours, model.shell_of_column, model.V, beta, sites, u, log_u,
        model.move, model.move_neighbours, model.delta_fn, model.n_species, model.is_flip
    )
    return energy + delta_total, n_accepted


@njit(cache=True)
def metropolis_kernel(species, neighbours, shell_of_column, V, beta, sites, u, log_u,
                      move, move_neighbours, delta_fn, n_species, is_flip):
    """Propose and test one move per entry of `sites`; return (total dE, accepted)."""
    delta_total = 0.0
    n_accepted = 0
    for k in range(sites.shape[0]):
        i, x = move(species, move_neighbours, sites[k], u[k], n_species)
        dE = delta_fn(species, neighbours, shell_of_column, V, i, x)
        if log_u[k] < -beta * dE:
            if is_flip:
                species[i] = x
                n_accepted += 1
            else:
                tmp = species[i]
                species[i] = species[x]
                species[x] = tmp
                if species[i] != species[x]:
                    n_accepted += 1
            delta_total += dE
    return delta_total, n_accepted


def reversible_tempering(species, energy, rng, model, r, beta_r, g_r, rate=1):
    """Run one simulated-tempering step; return (energies, new_r, n_accepted).

    A step is `rate` Metropolis sweeps at beta_r[r], then one attempt to move to a
    neighbouring rung, accepted with weight exp(-beta_r E + g_r). `energies` and
    `n_accepted` hold one entry per sweep, all run at the rung passed in.

    Sakai and Hukushima, arXiv:1601.04286; Nishikawa and Hukushima, arXiv:2610.08598.
    """

    if model.n_sites != species.shape[0]:
        raise ValueError(
            f"model was built for {model.n_sites} sites but species has {species.shape[0]}"
        )
    if len(beta_r) != len(g_r):
        raise ValueError(f"beta_r has {len(beta_r)} rungs but g_r has {len(g_r)}")
    if len(beta_r) < 2:
        raise ValueError(f"the ladder needs at least 2 rungs, got {len(beta_r)}")
    if not 0 <= r < len(beta_r):
        raise ValueError(f"r must satisfy 0 <= r < {len(beta_r)}, got {r}")
    if rate < 1:
        raise ValueError(f"rate must be at least 1, got {rate}")

    energies = np.empty((rate), dtype=float)
    accepted = np.empty((rate), dtype=np.int32)

    for i in range(rate):
        n = species.shape[0]
        sites = rng.integers(0, n, size=n)
        u = rng.random(n)
        log_u = np.log(rng.random(n))
        delta_total, n_accepted = metropolis_kernel(
                species, model.neighbours, model.shell_of_column, model.V, beta_r[r], sites, u, log_u,
                model.move, model.move_neighbours, model.delta_fn, model.n_species, model.is_flip
            )
        energy += delta_total
        energies[i] = energy
        accepted[i] = n_accepted

    R = len(beta_r)
    if r == 0:
        l = 1
    elif r == R - 1:
        l = R - 2
    else:
        l = r + rng.choice([-1, 1])

    q_fwd = 1.0 if r in (0, R-1) else 0.5
    q_rev = 1.0 if l in (0, R-1) else 0.5

    log_acc = (np.log(q_rev/q_fwd)
                - (beta_r[l] - beta_r[r]) * energy
                + g_r[l] - g_r[r])

    if np.log(rng.random()) < log_acc:
        r = l

    return energies, r, accepted


def nonreversible_tempering(species, energy, rng, model, r, eps, beta_r, g_r, delta,
                            rate=1):
    """Run one lifted tempering step; return (energies, new_r, new_eps, n_accepted).

    As `reversible_tempering`, with a direction eps in {-1, +1}: a move towards r + eps is
    proposed with probability (1 + delta) / 2, |delta| <= 1, and a rejected move may flip
    eps. delta = 0 recovers the reversible step.

    Sakai and Hukushima, arXiv:1601.04286; J. Phys.: Conf. Ser. 750, 012013 (2016).
    """

    def _select_l(r, eps):
        if r == 0:
            return 1
        if r == R - 1:
            return R - 2
        return r + 1 if rng.random() < _q(r, r + 1, eps) else r - 1

    def _q(r, l, eps):
        if r == 0:
            return 1.0 if l == 1 else 0.0
        if r == R - 1:
            return 1.0 if l == R - 2 else 0.0
        if abs(l - r) != 1:
            return 0.0
        return 0.5 * (1 + delta * eps * (l - r))

    def _log_ratio(r, l, eps, E):
        q_fwd = _q(r, l, eps)
        q_rev = _q(l, r, -eps)
        if q_fwd == 0 or q_rev == 0:
            return -np.inf
        return (np.log(q_rev) - np.log(q_fwd)
                - (beta_r[l] - beta_r[r]) * E
                + g_r[l] - g_r[r])

    def _A(r, eps, E):
        total = 0.0
        for l in (r - 1, r + 1):
            if 0 <= l < R:
                q_fwd = _q(r, l, eps)
                total += q_fwd * np.exp(min(0.0, _log_ratio(r, l, eps, E)))
        return total

    if model.n_sites != species.shape[0]:
        raise ValueError(
            f"model was built for {model.n_sites} sites but species has {species.shape[0]}"
        )
    if len(beta_r) != len(g_r):
        raise ValueError(f"beta_r has {len(beta_r)} rungs but g_r has {len(g_r)}")
    if len(beta_r) < 2:
        raise ValueError(f"the ladder needs at least 2 rungs, got {len(beta_r)}")
    if not 0 <= r < len(beta_r):
        raise ValueError(f"r must satisfy 0 <= r < {len(beta_r)}, got {r}")
    if eps not in (-1, 1):
        raise ValueError(f"eps must be -1 or +1, got {eps}")
    if abs(delta) > 1:
        raise ValueError(f"|delta| must be at most 1, got {delta}")
    if rate < 1:
        raise ValueError(f"rate must be at least 1, got {rate}")

    energies = np.empty((rate), dtype=float)
    accepted = np.empty((rate), dtype=np.int32)

    for i in range(rate):
        n = species.shape[0]
        sites = rng.integers(0, n, size=n)
        u = rng.random(n)
        log_u = np.log(rng.random(n))
        delta_total, n_accepted = metropolis_kernel(
                species, model.neighbours, model.shell_of_column, model.V, beta_r[r], sites, u, log_u,
                model.move, model.move_neighbours, model.delta_fn, model.n_species, model.is_flip
            )
        energy += delta_total
        energies[i] = energy
        accepted[i] = n_accepted

    R = len(beta_r)
    l = _select_l(r, eps)

    log_acc = _log_ratio(r, l, eps, energy)
    A_fwd, A_rev = _A(r, eps, energy), _A(r, -eps, energy)
    lam = max(0.0, A_rev - A_fwd) / (1 - A_fwd) if A_fwd < 1 else 0.0

    if np.log(rng.random()) < log_acc:
        r = l
    elif rng.random() < lam:
        eps *= -1

    return energies, r, eps, accepted