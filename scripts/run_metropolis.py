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


def main():
    raise NotImplementedError


if __name__ == "__main__":
    main()
