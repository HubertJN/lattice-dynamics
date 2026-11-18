"""Simulated annealing of a fixed-composition alloy on a cubic lattice.

Carries one configuration down a linear temperature ladder in kelvin and writes a
per-temperature summary to CSV, with energies in meV per atom.

Usage:
    python scripts/run_anneal.py --alloy alloys/example_binary.toml --size 8 8 8 \
        --T-start 1500 --T-stop 300 --n-temps 24 --burn 500 --sweeps 2000 --seed 1 \
        --move nn --out anneal.csv
"""
import argparse
import datetime
import time

import numpy as np
import pandas as pd
from tqdm import tqdm

import latdyn
from latdyn import alloy as alloy_module
from latdyn import analysis, hamiltonian, lattice, observables, sweeps, units
from latdyn import model as model_module

# Move name -> jitted proposal function from latdyn.model.
MOVES = {
    "any": model_module.any_pair,
    "nn": model_module.nearest_neighbour,
}


def parse_args():
    """Parse the command line and return the namespace."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--alloy", required=True,
                   help="TOML file of elements, composition and pair energies in meV")
    p.add_argument("--size", type=int, nargs="+", required=True, metavar="L",
                   help="number of unit CELLS along each axis; the atom count is this "
                        "times the lattice's sites per cell. L is the value per axis.")
    p.add_argument("--T-start", type=float, required=True,
                   help="start temperature in Kelvin")
    p.add_argument("--T-stop", type=float, required=True,
                   help="end temperature in Kelvin")
    p.add_argument("--n-temps", type=int, required=True, help="number of sampled temps")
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
    if not args.T_stop > 0:
        p.error("--T-stop must be greater than 0 K")

    if args.dynamics == "flip" and args.move is not None:
        p.error("--move does not apply to flip dynamics")
    if args.dynamics == "swap" and args.move is None:
        args.move = "any"
    if args.dynamics == "flip":
        args.move = "flip"
    if not args.T_start > args.T_stop:
        p.error("--T-start must be greater than --T-stop")
    if not args.n_temps >= 2:
        p.error("--n-temps must be at least 2")

    return args


def temperature_schedule(T_start, T_stop, n_temps):
    """Return n_temps temperatures from T_start down to T_stop, linearly spaced."""
    return np.linspace(T_start, T_stop, n_temps)


def standard_error(e):
    """Return the standard error of the mean of a correlated time series."""

    # A fully frozen chain gives a constant series, which has no autocorrelation
    # function: autocorrelation() would divide 0 by 0 and return nan.
    if e.var() == 0:
        return 0.0

    acf = analysis.autocorrelation(e)
    tau = analysis.integrated_autocorrelation_time(acf)

    return np.sqrt(2 * tau * e.var(ddof=1) / len(e))


def summarise(series):
    """Return (mean, population variance, standard error) of a time series."""
    return series.mean(), series.var(), standard_error(series)


def anneal(sizes, T_start, T_stop, n_temps, n_burn, n_sweeps, seed, alloy,
           move="any", progress=False, dynamics="swap"):
    """Anneal one configuration down the ladder; return (table, species, shell_table).

    `table` has one row per temperature: T, acceptance, and mean, variance and error of e
    (meV per atom) and m (magnetisation). `n_burn` sweeps are discarded at each temperature.
    """

    if alloy.lattice in lattice.LATTICES_2D:
        if alloy.n_shells != 1:
            raise ValueError(
                f"{alloy.lattice} lattice supports only 1 interaction shell so far, "
                f"but the alloy file defines {alloy.n_shells}"
            )
        shell_table = lattice.shell_neighbours_2d(sizes)
    else:
        shell_table = lattice.shell_neighbours_3d(sizes, alloy.n_shells, alloy.lattice)
    neighbours, shell_of_column = shell_table.table, shell_table.shell_of_column
    N = neighbours.shape[0]
    temperatures = temperature_schedule(T_start, T_stop, n_temps)
    V = alloy.pair_matrices()
    move_fn = model_module.flip if dynamics == "flip" else MOVES[move]
    model = model_module.Model(dynamics, move_fn, V, shell_table)
    rng = np.random.default_rng(seed)

    species = alloy.initial_species(N, rng)
    energy = hamiltonian.total_energy(species, neighbours, shell_of_column, V)
    print(alloy_module.describe_run(alloy, sizes, shell_table))
    n_species = V.shape[1]
    e = np.empty(n_sweeps)
    m = np.empty(n_sweeps)
    rows = []

    for t in tqdm(temperatures, desc="anneal", disable=not progress):
        beta = units.beta_from_kelvin(t)
        for _ in range(n_burn):
            energy, _ = sweeps.metropolis(
                species, beta, energy, rng, model
            )

        total_accepted = 0
        for i in range(n_sweeps):
            energy, n_accepted = sweeps.metropolis(
                species, beta, energy, rng, model
            )
            e[i] = observables.energy_per_site(energy, N)
            m[i] = observables.magnetisation(species, n_species)
            total_accepted += n_accepted

        e_mean, e_var, e_err = summarise(e)
        m_mean, m_var, m_err = summarise(m)
        rows.append({
            "T": t,
            "e_mean": e_mean, "e_var": e_var, "e_err": e_err,
            "m_mean": m_mean, "m_var": m_var, "m_err": m_err,
            "acceptance": total_accepted / (N * n_sweeps),
        })
    
    return pd.DataFrame(rows), species, shell_table


def write_output(path, table, params):
    """Write the summary table as CSV, with `params` as `# key = value` lines above it."""
    with open(path, "w") as f:
        f.writelines(f"# {key} = {value}\n" for key, value in params.items())
        table.to_csv(f, index=False, float_format="%.10g")


def main():
    """Parse arguments, run the anneal, write the CSV and print a short summary."""
    args = parse_args()
    alloy = alloy_module.load_alloy(args.alloy)

    n_axes = 2 if alloy.lattice in lattice.LATTICES_2D else 3
    if len(args.size) != n_axes:
        raise ValueError(
            f"{alloy.lattice} lattice needs {n_axes} values for --size, "
            f"got {len(args.size)}"
        )

    t0 = time.perf_counter()
    table, species, shell_table = anneal(
        args.size, args.T_start, args.T_stop, args.n_temps, args.burn, args.sweeps,
        args.seed, alloy, args.move, progress=args.progress,
        dynamics=args.dynamics
    )
    elapsed = time.perf_counter() - t0

    params = {
        **{f"L{axis}_cells": length for axis, length in zip("xyz", args.size)},
        "n_basis": shell_table.n_basis,
        "n_atoms": shell_table.table.shape[0],
        "shell_distances": " ".join(f"{d:.6g}" for d in shell_table.shell_distances),
        "shell_sizes": " ".join(str(z) for z in shell_table.shell_sizes),
        "T_start_K": args.T_start, "T_stop_K": args.T_stop, "n_temps": args.n_temps,
        **alloy.provenance(species),
        "units": "energy in meV per atom, variance in meV^2, temperature in K",
        "dynamics": args.dynamics,
        "move": args.move,
        "seed": args.seed, "burn": args.burn, "sweeps": args.sweeps,
        "latdyn_version": latdyn.__version__,
        "date": datetime.datetime.now(tz=datetime.UTC).isoformat(timespec="seconds"),
        "runtime_s": round(elapsed, 2),
    }
    write_output(args.out, table, params)
    print(f"Wrote {args.n_temps} temperatures to {args.out} in {elapsed:.1f} s")
    N = shell_table.table.shape[0]
    rate = (args.burn + args.sweeps) * N * args.n_temps / elapsed
    print(f"Performed {rate:.2e} Monte Carlo moves per second")


if __name__ == "__main__":
    main()
