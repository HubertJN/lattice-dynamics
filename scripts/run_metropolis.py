"""Run Metropolis on the 2D Ising model and write a time series to CSV.

Usage
-----
    python scripts/run_metropolis.py L T n_burn n_sweeps seed output.csv

Steps
-----
1. Parse the arguments (argparse).
2. Build the neighbour table and a numpy Generator from the seed.
3. Start from all spins +1 and compute the initial energy.
4. Run n_burn sweeps without recording.
5. Run n_sweeps sweeps, recording sweep, e, abs_m, acceptance.
6. Write the CSV, with comment lines at the top recording L, T and seed.
"""

import argparse
import datetime
import time

import numpy as np
import pandas as pd

import latdyn
from latdyn import ising, lattice, metropolis, observables


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("L", type=int, help="linear lattice size")
    p.add_argument("T", type=float, help="temperature in units of J/k_B")
    p.add_argument("--sweeps", type=int, required=True, help="measured sweeps")
    p.add_argument("--burn", type=int, default=1000, help="burn-in sweeps")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--J", type=float, default=1.0)
    p.add_argument("--h", type=float, default=0.0)
    p.add_argument("--start", choices=["ordered", "random"], default="ordered")
    p.add_argument("--out", required=True, help="output CSV path")

    return p.parse_args()

def run(L, T, n_burn, n_sweeps, seed, J=1.0, h=0.0, start="ordered"):
    """Run one simulation and return per-sweep e, m and acceptance arrays."""
    N = L * L
    beta = 1.0 / T
    rng = np.random.default_rng(seed)
    neighbours = lattice.square_neighbours(L)

    if start == "ordered":
        spins = -np.ones(N, dtype=np.int8)
    else:
        spins = np.choice(np.array([-1, +1], dtype=np.int8), size=N)
    energy = ising.total_energy(spins, neighbours, J, h)

    for _ in range(n_burn):
        energy, _ = metropolis.metropolis_sweep(spins, neighbours, beta, energy, rng, J, h)

    e = np.empty(n_sweeps)
    m = np.empty(n_sweeps)
    acceptance = np.empty(n_sweeps)
    for i in range(n_sweeps):
        energy, n_accepted = metropolis.metropolis_sweep(spins, neighbours, beta, energy, rng, J, h)
        e[i] = observables.energy_per_site(energy, N)
        m[i] = observables.magnetisation_per_site(spins)
        acceptance[i] = n_accepted / N

    return e, m, acceptance


def write_output(path, e, m, acceptance, params):
    """Write the time series as CSV, with the run parameters as # comments."""
    df = pd.DataFrame({
        "sweep": np.arange(e.shape[0]),
        "e": e,
        "m": m,
        "acceptance": acceptance,
    })
    with open(path, "w") as f:
        f.writelines(f"# {key} = {value}\n" for key, value in params.items())
        df.to_csv(f, index=False, float_format="%.10g")
    

def main():
    args = parse_args()
    t0 = time.perf_counter()
    e, m, acceptance = run(
        args.L, args.T, args.burn, args.sweeps, args.seed, args.J, args.h, args.start
    )
    elapsed = time.perf_counter() - t0

    params = {
        "L": args.L, "T": args.T, "J": args.J, "h": args.h,
        "seed": args.seed, "burn": args.burn, "sweeps": args.sweeps,
        "start": args.start,
        "latdyn_version": latdyn.__version__,
        "date": datetime.datetime.now(tz=datetime.timezone.utc).isoformat(timespec="seconds"),
        "runtime_s": round(elapsed, 2),
    }
    write_output(args.out, e, m, acceptance, params)
    print(f"Wrote {args.sweeps} sweeps to {args.out} in {elapsed:.1f} s")
    rate = (args.burn + args.sweeps) * args.L**2 / elapsed
    print(f"Performed {rate:.2e} Monte Carlo moves per second")


if __name__ == "__main__":
    main()
