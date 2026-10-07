"""Run Kawasaki (swap) Metropolis on a cubic lattice and write a time series to CSV.

Usage
-----
    python scripts/run_metropolis.py --T 4.5 --size 8 8 8 --sweeps 10000 --seed 1 --out out.csv
    python scripts/run_metropolis.py --T 4.5 --size 8 8 8 --sweeps 10000 --seed 1 \
        --move nn --fraction 0.3 --out out.csv

Steps
-----
1. Parse the arguments (argparse).
2. Build the neighbour table, the Ising pair matrix and a numpy Generator from the seed.
3. Place round(fraction * N) sites of species 1 at random and compute the initial energy.
4. Run n_burn sweeps without recording.
5. Run n_sweeps sweeps, recording sweep, e, acceptance.
6. Write the CSV, with comment lines at the top recording the run parameters.
"""

import argparse
import datetime
import time

import numpy as np
import pandas as pd

import latdyn
from latdyn import hamiltonian, lattice, moves, observables, sweep

# Move name -> jitted proposal function from latdyn.moves.
MOVES = {
    "any": moves.any_pair,
    "nn": moves.nearest_neighbour,
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--size", type=int, nargs=3, required=True, metavar=("Lx", "Ly", "Lz"),
                   help="lattice lengths")
    p.add_argument("--T", type=float, required=True, help="temperature in units of J/k_B")
    p.add_argument("--sweeps", type=int, required=True, help="measured sweeps")
    p.add_argument("--burn", type=int, default=1000, help="burn-in sweeps")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--J", type=float, default=1.0)
    p.add_argument("--fraction", type=float, default=0.5,
                   help="fraction of sites holding species 1 (conserved by swaps)")
    p.add_argument("--move", choices=list(MOVES), default="any", help="swap proposal")
    p.add_argument("--out", required=True, help="output CSV path")

    args = p.parse_args()
    if not 0.0 <= args.fraction <= 1.0:
        p.error("--fraction must be between 0 and 1")

    return args


def run(sizes, T, n_burn, n_sweeps, seed, J=1.0, fraction=0.5, move="any"):
    """Run one simulation and return per-sweep e and acceptance arrays."""
    neighbours = lattice.cubic_neighbours(*sizes)
    N = neighbours.shape[0]
    beta = 1.0 / T
    V = hamiltonian.ising_pair_matrix(J)
    move_fn = MOVES[move]
    rng = np.random.default_rng(seed)

    species = np.zeros(N, dtype=np.int8)
    species[rng.choice(N, size=round(fraction * N), replace=False)] = 1
    energy = hamiltonian.total_energy(species, neighbours, V)

    for _ in range(n_burn):
        energy, _ = sweep.sweep(species, neighbours, V, beta, energy, rng, move_fn)

    e = np.empty(n_sweeps)
    acceptance = np.empty(n_sweeps)
    for i in range(n_sweeps):
        energy, n_accepted = sweep.sweep(species, neighbours, V, beta, energy, rng, move_fn)
        e[i] = observables.energy_per_site(energy, N)
        acceptance[i] = n_accepted / N

    return e, acceptance


def write_output(path, e, acceptance, params):
    """Write the time series as CSV, with the run parameters as # comments."""
    df = pd.DataFrame({
        "sweep": np.arange(e.shape[0]),
        "e": e,
        "acceptance": acceptance,
    })
    with open(path, "w") as f:
        f.writelines(f"# {key} = {value}\n" for key, value in params.items())
        df.to_csv(f, index=False, float_format="%.10g")


def main():
    args = parse_args()
    t0 = time.perf_counter()
    e, acceptance = run(
        args.size, args.T, args.burn, args.sweeps, args.seed, args.J, args.fraction, args.move
    )
    elapsed = time.perf_counter() - t0

    params = {
        **{f"L{axis}": length for axis, length in zip("xyz", args.size)},
        "T": args.T, "J": args.J, "fraction": args.fraction, "move": args.move,
        "seed": args.seed, "burn": args.burn, "sweeps": args.sweeps,
        "latdyn_version": latdyn.__version__,
        "date": datetime.datetime.now(tz=datetime.timezone.utc).isoformat(timespec="seconds"),
        "runtime_s": round(elapsed, 2),
    }
    write_output(args.out, e, acceptance, params)
    print(f"Wrote {args.sweeps} sweeps to {args.out} in {elapsed:.1f} s")
    N = int(np.prod(args.size))
    rate = (args.burn + args.sweeps) * N / elapsed
    print(f"Performed {rate:.2e} Monte Carlo moves per second")


if __name__ == "__main__":
    main()
