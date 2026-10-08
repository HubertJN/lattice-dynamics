"""Run Kawasaki (swap) Metropolis on a cubic lattice and write a time series to CSV.

Temperature is in Kelvin and pair energies come from the alloy file in meV per bond, so
the recorded energies are meV per atom.

Usage
-----
    python scripts/run_metropolis.py --alloy alloys/example_binary.toml --T 900 \
        --size 8 8 8 --sweeps 10000 --seed 1 --out out.csv
    python scripts/run_metropolis.py --alloy alloys/example_quaternary.toml --T 1200 \
        --size 8 8 8 --sweeps 10000 --seed 1 --move nn --out out.csv
"""

import argparse
import datetime
import time

import numpy as np
import pandas as pd

import latdyn
from latdyn import alloy as alloy_module
from latdyn import hamiltonian, lattice, moves, observables, sweep, units

# Move name -> jitted proposal function from latdyn.moves.
MOVES = {
    "any": moves.any_pair,
    "nn": moves.nearest_neighbour,
}

# Lattices this script can build. The alloy file must have been derived for one of them.
LATTICES = ("cubic",)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--alloy", required=True,
                   help="TOML file of elements, composition and pair energies in meV")
    p.add_argument("--size", type=int, nargs=3, required=True, metavar=("Lx", "Ly", "Lz"),
                   help="lattice lengths")
    p.add_argument("--T", type=float, required=True, help="temperature in Kelvin")
    p.add_argument("--sweeps", type=int, required=True, help="measured sweeps")
    p.add_argument("--burn", type=int, default=1000, help="burn-in sweeps")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--move", choices=list(MOVES), default="any", help="swap proposal")
    p.add_argument("--out", required=True, help="output CSV path")

    args = p.parse_args()
    if args.T <= 0:
        p.error("--T must be greater than 0 K")

    return args


def run(sizes, T, n_burn, n_sweeps, seed, alloy, move="any"):
    """Run one simulation and return per-sweep e and acceptance arrays.

    Parameters
    ----------
    sizes : sequence of int
        Lattice lengths (Lx, Ly, Lz).
    T : float
        Temperature in Kelvin.
    n_burn : int
        Sweeps discarded before measuring.
    n_sweeps : int
        Measured sweeps.
    seed : int
    alloy : latdyn.alloy.Alloy
        Elements, composition and shell-1 pair energies in meV per bond.
    move : str
        Key of MOVES.

    Returns
    -------
    tuple
        (e, acceptance, species). e is meV per atom, one entry per sweep; acceptance is
        the fraction of proposals accepted; species is the final configuration, whose
        composition is recorded in the output.
    """
    if alloy.lattice not in LATTICES:
        raise ValueError(
            f"{alloy.path}: pair energies were derived for {alloy.lattice!r}, but this "
            f"script can build {', '.join(LATTICES)}"
        )

    neighbours = lattice.cubic_neighbours(*sizes)
    N = neighbours.shape[0]
    beta = units.beta_from_kelvin(T)
    V = alloy.pair_matrix(shell=1)
    move_fn = MOVES[move]
    rng = np.random.default_rng(seed)

    species = alloy.initial_species(N, rng)
    energy = hamiltonian.total_energy(species, neighbours, V)

    for _ in range(n_burn):
        energy, _ = sweep.sweep(species, neighbours, V, beta, energy, rng, move_fn)

    e = np.empty(n_sweeps)
    acceptance = np.empty(n_sweeps)
    for i in range(n_sweeps):
        energy, n_accepted = sweep.sweep(species, neighbours, V, beta, energy, rng, move_fn)
        e[i] = observables.energy_per_site(energy, N)
        acceptance[i] = n_accepted / N

    return e, acceptance, species


def write_output(path, e, acceptance, params):
    """Write the time series as CSV, with the run parameters as # comments."""
    df = pd.DataFrame({
        "sweep": np.arange(e.shape[0]),
        "e_meV": e,
        "acceptance": acceptance,
    })
    with open(path, "w") as f:
        f.writelines(f"# {key} = {value}\n" for key, value in params.items())
        df.to_csv(f, index=False, float_format="%.10g")


def main():
    args = parse_args()
    alloy = alloy_module.load_alloy(args.alloy)
    t0 = time.perf_counter()
    e, acceptance, species = run(
        args.size, args.T, args.burn, args.sweeps, args.seed, alloy, args.move
    )
    elapsed = time.perf_counter() - t0

    params = {
        **{f"L{axis}": length for axis, length in zip("xyz", args.size)},
        "T_K": args.T,
        **alloy.provenance(species),
        "units": "energy in meV per atom, temperature in K",
        "move": args.move,
        "seed": args.seed, "burn": args.burn, "sweeps": args.sweeps,
        "latdyn_version": latdyn.__version__,
        "date": datetime.datetime.now(tz=datetime.UTC).isoformat(timespec="seconds"),
        "runtime_s": round(elapsed, 2),
    }
    write_output(args.out, e, acceptance, params)
    print(f"Wrote {args.sweeps} sweeps to {args.out} in {elapsed:.1f} s")
    N = int(np.prod(args.size))
    rate = (args.burn + args.sweeps) * N / elapsed
    print(f"Performed {rate:.2e} Monte Carlo moves per second")


if __name__ == "__main__":
    main()
