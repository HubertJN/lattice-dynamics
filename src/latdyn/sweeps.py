"""Sweep algorithms over a `latdyn.model.Model`. A sweep is N proposed moves.

metropolis              accept each move with probability min(1, exp(-beta dE))
wang_landau             accept each move with probability min(1, g(E) / g(E')), updating g
reversible_tempering    Metropolis sweeps with moves along a ladder of temperatures
nonreversible_tempering the same with a direction variable that breaks detailed balance
rung_attempts           numba kernel for the lifted rung moves at a fixed configuration
"""

import functools

import numpy as np
from numba import njit

# Largest number of moves passed to a kernel at once; the random numbers for a block take
# 24 bytes per move, so about 25 MB.
MOVES_PER_CALL = 2**20


def metropolis(species, beta, energy, rng, model):
    """Run one Metropolis sweep on `species` in place; return (new_energy, n_accepted)."""
    if model.n_sites != species.shape[0]:
        raise ValueError(
            f"model was built for {model.n_sites} sites but species has {species.shape[0]}"
        )

    n = species.shape[0]
    sites = rng.integers(0, n, size=n)
    u = rng.random(n)
    log_u = -rng.standard_exponential(n)  # ln u for uniform u, drawn directly
    delta_total, n_accepted = metropolis_kernel(model)(
        species, model.neighbours, model.shell_of_column, model.V, beta, sites, u, log_u,
        model.move_neighbours, model.n_species
    )
    return energy + delta_total, n_accepted


# The kernels are built once per (move, delta_fn, is_flip) with those fixed at compile
# time, rather than taking them as arguments: numba then inlines them, and a call costs
# about 0.5 us instead of 5 us, which dominates small systems. Kernels built in a function
# can't use numba's disk cache, so each process compiles them once.

def metropolis_kernel(model):
    """Return the Metropolis kernel for the model's proposal and energy change."""
    return _metropolis_kernel(model.move, model.delta_fn, model.is_flip)


@functools.cache
def _metropolis_kernel(move, delta_fn, is_flip):
    @njit
    def kernel(species, neighbours, shell_of_column, V, beta, sites, u, log_u,
               move_neighbours, n_species):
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

    return kernel


def wang_landau(species, energy, rng, model, ln_g, hist, log_f, e_min, bin_width,
                n_sweeps=1):
    """Run n_sweeps Wang-Landau sweeps on `species` in place; return (new_energy,
    n_accepted).

    A move from energy E to E' is accepted with probability min(1, g(E) / g(E')), and
    rejected if E' falls outside the bins. After every move, accepted or not, the bin of
    the current energy has ln_g raised by log_f and hist raised by 1; both are changed in
    place. Bin b is centred on e_min + b * bin_width.

    Several sweeps in one call skip the per-sweep checks and random-number calls, which
    matters for small systems. The moves go to the kernel in blocks of at most
    MOVES_PER_CALL, to bound the memory of the random numbers.

    Wang and Landau, Phys. Rev. Lett. 86, 2050 (2001).
    """
    if model.n_sites != species.shape[0]:
        raise ValueError(
            f"model was built for {model.n_sites} sites but species has {species.shape[0]}"
        )
    if len(ln_g) != len(hist):
        raise ValueError(f"ln_g has {len(ln_g)} bins but hist has {len(hist)}")
    if bin_width <= 0:
        raise ValueError(f"bin_width must be positive, got {bin_width}")
    b = int(np.floor((energy - e_min) / bin_width + 0.5))
    if not 0 <= b < len(ln_g):
        raise ValueError(f"energy {energy} is outside the {len(ln_g)} bins from e_min {e_min}")

    if n_sweeps < 1:
        raise ValueError(f"n_sweeps must be at least 1, got {n_sweeps}")

    n = species.shape[0]
    kernel = wang_landau_kernel(model)
    n_accepted = 0
    remaining = n_sweeps * n
    while remaining > 0:
        k = min(remaining, MOVES_PER_CALL)
        sites = rng.integers(0, n, size=k)
        u = rng.random(k)
        log_u = -rng.standard_exponential(k)  # ln u for uniform u, drawn directly
        energy, accepted = kernel(
            species, model.neighbours, model.shell_of_column, model.V, energy, ln_g, hist,
            log_f, e_min, bin_width, sites, u, log_u, model.move_neighbours, model.n_species
        )
        n_accepted += accepted
        remaining -= k
    return energy, n_accepted


def wang_landau_kernel(model):
    """Return the Wang-Landau kernel for the model's proposal and energy change."""
    return _wang_landau_kernel(model.move, model.delta_fn, model.is_flip)


@functools.cache
def _wang_landau_kernel(move, delta_fn, is_flip):
    @njit
    def kernel(species, neighbours, shell_of_column, V, energy, ln_g, hist, log_f, e_min,
               bin_width, sites, u, log_u, move_neighbours, n_species):
        """Propose and test one Wang-Landau move per entry of `sites`; return
        (energy, accepted)."""
        n_bins = ln_g.shape[0]
        b = int(np.floor((energy - e_min) / bin_width + 0.5))
        n_accepted = 0
        for k in range(sites.shape[0]):
            i, x = move(species, move_neighbours, sites[k], u[k], n_species)
            dE = delta_fn(species, neighbours, shell_of_column, V, i, x)
            b_new = int(np.floor((energy + dE - e_min) / bin_width + 0.5))
            if 0 <= b_new < n_bins and log_u[k] < ln_g[b] - ln_g[b_new]:
                if is_flip:
                    species[i] = x
                    n_accepted += 1
                else:
                    tmp = species[i]
                    species[i] = species[x]
                    species[x] = tmp
                    if species[i] != species[x]:
                        n_accepted += 1
                energy += dE
                b = b_new
            # Update the bin the walker is in now, whether the move was accepted or not.
            ln_g[b] += log_f
            hist[b] += 1
        return energy, n_accepted

    return kernel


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
        log_u = -rng.standard_exponential(n)  # ln u for uniform u, drawn directly
        delta_total, n_accepted = metropolis_kernel(model)(
            species, model.neighbours, model.shell_of_column, model.V, beta_r[r], sites, u,
            log_u, model.move_neighbours, model.n_species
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
                            rate=1, n_attempts=1):
    """Run one lifted tempering step; return (energies, new_r, new_eps, n_accepted, rungs).

    As `reversible_tempering`, with a direction eps in {-1, +1}: a move towards r + eps is
    proposed with probability (1 + delta) / 2, |delta| <= 1, and a rejected move may flip
    eps. delta = 0 recovers the reversible step.

    After the sweeps, `n_attempts` rung moves (l in Nishikawa and Hukushima) are tried at
    the fixed configuration. Each leaves the joint distribution invariant, so any number
    does. `rungs` holds the rung after each attempt; its last entry is new_r.

    Sakai and Hukushima, arXiv:1601.04286; J. Phys.: Conf. Ser. 750, 012013 (2016);
    Nishikawa and Hukushima, arXiv:2610.08598.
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
    if eps not in (-1, 1):
        raise ValueError(f"eps must be -1 or +1, got {eps}")
    if abs(delta) > 1:
        raise ValueError(f"|delta| must be at most 1, got {delta}")
    if rate < 1:
        raise ValueError(f"rate must be at least 1, got {rate}")
    if n_attempts < 1:
        raise ValueError(f"n_attempts must be at least 1, got {n_attempts}")

    energies = np.empty((rate), dtype=float)
    accepted = np.empty((rate), dtype=np.int32)

    for i in range(rate):
        n = species.shape[0]
        sites = rng.integers(0, n, size=n)
        u = rng.random(n)
        log_u = -rng.standard_exponential(n)  # ln u for uniform u, drawn directly
        delta_total, n_accepted = metropolis_kernel(model)(
            species, model.neighbours, model.shell_of_column, model.V, beta_r[r], sites, u,
            log_u, model.move_neighbours, model.n_species
        )
        energy += delta_total
        energies[i] = energy
        accepted[i] = n_accepted

    u_select = rng.random(n_attempts)
    log_u_acc = -rng.standard_exponential(n_attempts)  # ln u, as above
    u_flip = rng.random(n_attempts)
    r, eps, rungs = rung_attempts(
        r, eps, energy, np.asarray(beta_r, dtype=float), np.asarray(g_r, dtype=float), delta,
        u_select, log_u_acc, u_flip
    )

    return energies, r, eps, accepted, rungs


@njit(cache=True)
def _q(r, l, eps, R, delta):
    """Return the probability of proposing rung l from rung r with direction eps."""
    if r == 0:
        return 1.0 if l == 1 else 0.0
    if r == R - 1:
        return 1.0 if l == R - 2 else 0.0
    if abs(l - r) != 1:
        return 0.0
    return 0.5 * (1 + delta * eps * (l - r))


@njit(cache=True)
def _log_ratio(r, l, eps, E, beta_r, g_r, delta):
    """Return the log acceptance ratio of the lifted move r -> l at energy E."""
    R = len(beta_r)
    q_fwd = _q(r, l, eps, R, delta)
    q_rev = _q(l, r, -eps, R, delta)
    if q_fwd == 0 or q_rev == 0:
        return -np.inf
    return (np.log(q_rev) - np.log(q_fwd)
            - (beta_r[l] - beta_r[r]) * E
            + g_r[l] - g_r[r])


@njit(cache=True)
def _A(r, eps, E, beta_r, g_r, delta):
    """Return the probability that a move out of rung r with direction eps is accepted."""
    R = len(beta_r)
    total = 0.0
    for l in (r - 1, r + 1):
        if 0 <= l < R:
            q_fwd = _q(r, l, eps, R, delta)
            total += q_fwd * np.exp(min(0.0, _log_ratio(r, l, eps, E, beta_r, g_r, delta)))
    return total


@njit(cache=True)
def rung_attempts(r, eps, E, beta_r, g_r, delta, u_select, log_u_acc, u_flip):
    """Try one lifted rung move per entry of `u_select` at fixed energy E; return
    (new_r, new_eps, rungs), where rungs holds the rung after each attempt."""
    R = len(beta_r)
    rungs = np.empty(u_select.shape[0], dtype=np.int64)

    for k in range(u_select.shape[0]):
        if r == 0:
            l = 1
        elif r == R - 1:
            l = R - 2
        elif u_select[k] < _q(r, r + 1, eps, R, delta):
            l = r + 1
        else:
            l = r - 1

        log_acc = _log_ratio(r, l, eps, E, beta_r, g_r, delta)
        A_fwd = _A(r, eps, E, beta_r, g_r, delta)
        A_rev = _A(r, -eps, E, beta_r, g_r, delta)
        lam = max(0.0, A_rev - A_fwd) / (1 - A_fwd) if A_fwd < 1 else 0.0

        if log_u_acc[k] < log_acc:
            r = l
        elif u_flip[k] < lam:
            eps = -eps
        rungs[k] = r

    return r, eps, rungs