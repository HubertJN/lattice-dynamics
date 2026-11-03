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
from tqdm import tqdm

import latdyn
from latdyn import alloy as alloy_module
from latdyn import hamiltonian, lattice, moves, observables, sweep, units

# Move name -> jitted proposal function from latdyn.moves.
MOVES = {
    "any": moves.any_pair,
    "nn": moves.nearest_neighbour,
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--alloy", required=True,
                   help="TOML file of elements, composition and pair energies in meV")
    p.add_argument("--size", type=int, nargs="+", required=True, metavar=("L"),
                   help="number of unit CELLS along each axis; the atom count is this "
                        "times the lattice's sites per cell. L is the value per axis.")
    p.add_argument("--T", type=float, required=True, help="temperature in Kelvin")
    p.add_argument("--sweeps", type=int, required=True, help="measured sweeps")
    p.add_argument("--burn", type=int, default=1000, help="burn-in sweeps")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--move", choices=list(MOVES), default=None,
                   help="swap proposal (swap dynamics only, default any)")
    p.add_argument("--dynamics", choices=["swap", "flip"], default="swap",
                   help="swap conserves composition; flip changes one site's species "
                        "and does not")
    p.add_argument("--out", required=True, help="output CSV path")
    p.add_argument("--progress", action="store_true", help="show a progress bar")

    args = p.parse_args()
    if args.T <= 0:
        p.error("--T must be greater than 0 K")

    if args.dynamics == "flip" and args.move is not None:
        p.error("--move does not apply to flip dynamics")
    if args.dynamics == "swap" and args.move is None:
        args.move = "any"
    if args.dynamics == "flip":
        args.move = "flip"

    return args


def run(sizes, T, n_burn, n_sweeps, seed, alloy, move="any", progress=False, dynamics="swap"):
    """Run one simulation and return per-sweep e and acceptance arrays.

    Parameters
    ----------
    sizes : sequence of int
        Number of cells along x, y and z. The atom count is this times the lattice's
        sites per cell.
    T : float
        Temperature in Kelvin.
    n_burn : int
        Sweeps discarded before measuring.
    n_sweeps : int
        Measured sweeps.
    seed : int
    alloy : latdyn.alloy.Alloy
        Elements, composition, lattice and per-shell pair energies in meV per bond.
    move : str
        Key of MOVES. Ignored for flip dynamics.
    progress : bool
        Show a progress bar for the burn-in and measured sweeps.
    dynamics : {"swap", "flip"}
        Swap two sites, or change the species on one site.

    Returns
    -------
    tuple
        (table, species, shell_table). table is a DataFrame with one row per measured
        sweep and columns sweep, e (meV per atom), m (magnetisation, see
        observables.magnetisation) and acceptance (the fraction of proposals accepted).
        species is the final configuration; shell_table describes the geometry that was
        built.
    """
    if len(sizes) == 3:
        shell_table = lattice.shell_neighbours(sizes, alloy.n_shells, alloy.lattice)
    if len(sizes) == 2:
        if alloy.n_shells != 1:
            raise ValueError(
                f"{alloy.lattice} lattice supports only 1 interaction shell so far, "
                f"but the alloy file defines {alloy.n_shells}"
            )
        shell_table = lattice.shell_neighbours_2d(sizes)
    neighbours, shell_of_column = shell_table.table, shell_table.shell_of_column
    N = neighbours.shape[0]
    beta = units.beta_from_kelvin(T)
    V = alloy.pair_matrices()
    move_fn = moves.flip if dynamics == "flip" else MOVES[move]
    rng = np.random.default_rng(seed)

    # Swaps exchange touching atoms, so proposals come from the first shell alone even
    # when the energy accounts for further ones. The copy keeps the array contiguous.
    move_neighbours = np.ascontiguousarray(neighbours[:, :shell_table.shell_sizes[0]])

    species = alloy.initial_species(N, rng)
    energy = hamiltonian.total_energy(species, neighbours, shell_of_column, V)
    print(alloy_module.describe_run(alloy, sizes, shell_table))

    for _ in tqdm(range(n_burn), desc="burn", disable=not progress):
        energy, _ = sweep.sweep(species, neighbours, shell_of_column, V, beta, energy,
                                rng, move_fn, move_neighbours, dynamics=dynamics)

    n_species = V.shape[1]
    e = np.empty(n_sweeps)
    m = np.empty(n_sweeps)
    acceptance = np.empty(n_sweeps)
    for i in tqdm(range(n_sweeps), desc="measure", disable=not progress):
        energy, n_accepted = sweep.sweep(species, neighbours, shell_of_column, V, beta,
                                         energy, rng, move_fn, move_neighbours, dynamics=dynamics)
        e[i] = observables.energy_per_site(energy, N)
        m[i] = observables.magnetisation(species, n_species)
        acceptance[i] = n_accepted / N

    table = pd.DataFrame({
        "sweep": np.arange(n_sweeps),
        "e": e,
        "m": m,
        "acceptance": acceptance,
    })

    return table, species, shell_table


def write_output(path, table, params):
    """Write the time series as CSV, with the run parameters as # comments."""
    with open(path, "w") as f:
        f.writelines(f"# {key} = {value}\n" for key, value in params.items())
        table.to_csv(f, index=False, float_format="%.10g")


def main():
    args = parse_args()
    alloy = alloy_module.load_alloy(args.alloy)

    n_axes = 2 if alloy.lattice in lattice.LATTICES_2D else 3
    if len(args.size) != n_axes:
        raise ValueError(
            f"{alloy.lattice} lattice needs {n_axes} values for --size, "
            f"got {len(args.size)}"
        )

    t0 = time.perf_counter()
    table, species, shell_table = run(
        args.size, args.T, args.burn, args.sweeps, args.seed, alloy, args.move,
        progress=args.progress, dynamics=args.dynamics
    )
    elapsed = time.perf_counter() - t0
    N = shell_table.table.shape[0]

    params = {
        **{f"L{axis}_cells": length for axis, length in zip("xyz", args.size)},
        "n_basis": shell_table.n_basis,
        "n_atoms": N,
        "shell_distances": " ".join(f"{d:.6g}" for d in shell_table.shell_distances),
        "shell_sizes": " ".join(str(z) for z in shell_table.shell_sizes),
        "T_K": args.T,
        **alloy.provenance(species),
        "units": "energy in meV per atom, temperature in K",
        "dynamics": args.dynamics,
        "move": args.move,
        "seed": args.seed, "burn": args.burn, "sweeps": args.sweeps,
        "latdyn_version": latdyn.__version__,
        "date": datetime.datetime.now(tz=datetime.UTC).isoformat(timespec="seconds"),
        "runtime_s": round(elapsed, 2),
    }
    write_output(args.out, table, params)
    print(f"Wrote {args.sweeps} sweeps to {args.out} in {elapsed:.1f} s")
    rate = (args.burn + args.sweeps) * N / elapsed
    print(f"Performed {rate:.2e} Monte Carlo moves per second")


if __name__ == "__main__":
    main()
