# SKILLS.md: Claude's working notes on lattice-dynamics

Snapshot taken 2026-11-23 on branch `dev-tempering` at `368d7a9` (clean tree, 20/20 tests pass,
`ruff check .` clean). Re-verify anything here before relying on it.

## How to behave here (from CLAUDE.md, condensed)

- Hubert writes the code. I guide, explain and review. No implementation code unless they
  ask for a specific piece; small diagnostic print snippets are fine.
- Tests: before writing any test, describe it (what it checks, system, tolerance) and wait
  for approval. Never add tests automatically, even alongside code I was asked to write.
- One small task at a time. Wait for "done", review, then give the next one. No long to-do lists.
- "I'm lost" means shrink the step to one small change (even one line), with nothing extra.
- Explaining code: small chunks with line numbers, and name the Python idioms as they come up.
- Reviewing: run `pytest`, point out problems, hint (line + what is wrong), never replacement code.
- Keep it simple. Ask before new classes, abstractions or dependencies. Prefer a sibling
  function over generalising an existing one.
- Never touch `learning/`, `test.csv` or `scripts/test.ipynb`. Don't tidy unrequested files.
- Commits: short, past tense ("Added X"). Memory overrides CLAUDE.md here: I may add the
  Co-Authored-By line.
- Numba `@njit` functions take only arrays, scalars and tuples.
- Keep the module docstring list in `src/latdyn/__init__.py` in sync with the modules.
- There is no PLAN.md: ask what we are working on at the start of a session.

## Commands

```
source .venv/bin/activate
pytest                       # ~3 s, 20 tests
pytest tests/test_sweeps.py -k name
ruff check .                 # line length 100, learning/ excluded
```

## Library map (`src/latdyn/`, ~700 lines)

| Module | What it holds |
| --- | --- |
| `lattice` | `LATTICES_3D` (cubic, bcc, fcc), `LATTICES_2D` (square). `shell_neighbours_3d(lengths, n_shells, name)` and `shell_neighbours_2d(lengths)` (nearest neighbours only) return a `ShellTable` NamedTuple: `table` (n_sites, z_total), `shell_of_column`, `shell_sizes`, `shell_distances`, `n_basis`. Flat index `((x*Ly+y)*Lz+z)*n_basis+b`. Boxes need L >= 3 to avoid self-images. |
| `alloy` | `load_alloy(path)` reads and validates a TOML file into a frozen `Alloy` dataclass. `pair_matrices()` gives V with shape (n_shells, n, n) in meV per bond. `initial_species(n_sites, rng)` gives an int8 config by largest-remainder rounding. Also `provenance()` and `describe_run()`. |
| `hamiltonian` | njit `total_energy`, `delta_energy_swap(…, i, j)`, `delta_energy_flip(…, i, new)`. All take `(species, neighbours, shell_of_column, V, …)`. |
| `model` | njit proposals `any_pair`, `nearest_neighbour` (Kawasaki), `flip`, all with signature `move(species, neighbours, site, u, n_species) -> (i, x)`. `Model(kind, move, V, shell_table, delta_fn=None)` validates that the pieces fit; kind is "swap" or "flip". Has `move_neighbours` (first shell only for nearest_neighbour), `is_flip`, `n_sites`. |
| `sweeps` | `metropolis(species, beta, energy, rng, model) -> (energy, n_acc)` wraps the njit `metropolis_kernel`. `reversible_tempering(species, energy, rng, model, r, beta_r, g_r, rate=1) -> (energies, r, accepted)`. `nonreversible_tempering(…, r, eps, beta_r, g_r, delta, rate=1) -> (energies, r, eps, accepted)` is lifted ST (Sakai & Hukushima), with delta=0 giving the reversible case. The tempering functions are plain Python around the kernel. |
| `weights` | njit `thermo_integrator(beta_r, energies, rung) -> g_r`: trapezoid thermodynamic integration of <E>, with g_0 = 0. |
| `observables` | `energy_per_site`, `magnetisation` (Potts). |
| `analysis` | `autocorrelation` (FFT), `integrated_autocorrelation_time` (window c=5), `relaxation(x, x_eq, n_points)` (S&H Eq. 18, log-spaced steps, averaged over runs). |
| `units` | `K_B` in meV/K, `beta_from_kelvin`. |

Conventions: energies in meV, temperatures in K, `beta` in 1/meV. `species` is an int8 array
mutated in place, and running energy is tracked incrementally.

## Other directories

- `scripts/run_metropolis.py`, `scripts/run_anneal.py`: argparse CLIs (alloy TOML, `--size` in
  cells, T in K, `--move any|nn`, dynamics swap or flip) that write CSV through pandas. They use
  `Model` and `sweeps.metropolis` but do **not** use tempering yet.
- `alloys/`: `example_binary.toml` (Ising J=1 meV on cubic, Tc ≈ 52 K), `example_binary_2d`,
  `example_cuzn`, `example_alticrmo`. TOML has `[alloy]` (name, elements, composition, lattice)
  and `[[interactions.shells]]` (shell, V), with shells contiguous from 1.
- `tests/test_lattice.py`: coordination numbers, bond symmetry, Ising energy against a manual sum.
- `tests/test_sweeps.py`: swap conservation, Metropolis <E> against exact enumeration of a 3x3
  Ising model (512 states), tempering rung occupancy and <E> per rung for reversible and lifted
  (delta 0.5, 1), and thermo_integrator converging to exact g_r. Uses 4-sigma blocking checks.
- `references/`: PDFs on irreversible simulated tempering and free energy with tempering.
- `learning/` (read-only for me): `simulated_tempering.ipynb` (4x4 Ising, compares Metropolis,
  ST and lifted ST, plus relaxation runs saved to `learning/data/relaxation_runs.parquet`), `kolmogorov.ipynb`
  (Müller-Brown committor with a torch MLP; skeleton with `NotImplementedError` stubs),
  `ecmc_tutorial.ipynb` (lifted random walk and event-chain MC exercises), `test.ipynb`.

## Where the project is heading

Recent arc on `dev-tempering` (15 commits ahead of `main`, which stops at `0ab6c37`):
the dynamics class became `Model`, reversible and lifted simulated tempering were added, the
tests were rewritten as physics checks, then `weights.thermo_integrator`, `analysis.relaxation`
and Parquet relaxation runs (reproducing Sakai & Hukushima Fig. 3). Likely next steps (to
confirm with Hubert, not assumed): adaptive or iterative g_r estimation, tempering in the
scripts or for alloys, the Kolmogorov committor notebook, or merging into `main`.

Other branches: `dev-alloy-anneal` (old, already in main), `dev-ising` (real CuZn/AlTiCrMo pair
interactions, undersized-box warning), `dev-wang-landau` and `kawasaki` (same tip: serial
Wang-Landau with LP energy bounds). These are not merged here.

## References (`references/`, scanned PDFs, so read them with Read and `pages`, not pdftotext)

- `irreversible_simulated_tempering.pdf`: Sakai & Hukushima, arXiv:1601.04286. Lifted ST with
  SDBC (Eqs 13–16, which our `nonreversible_tempering` implements). Uses the exact g_r. Their
  benchmark is the 2D Ising model with L=32, beta 0.2–0.5. Relaxation function Eq 18 (Fig 3),
  tau_relax ~ R for delta != 0 and ~ R² for delta = 0.
- `irreversible_simulated_tempering_algo.pdf`: Sakai & Hukushima, J. Phys. Conf. Ser. 750,
  012013 (2016). On-the-fly TI: start on the coldest rung, use running <E>_r over the
  *whole* history, apply the trapezoid update after every MCS, and unlock rung r+1 on the first
  visit. Accuracy measured as g/g_exact − 1 (Fig 2), cost as total MCS against R (Fig 1).
- `free_energy_with_tempering.pdf`: Nishikawa & Hukushima, arXiv:2610.08598 (WLST).
  - WL in temperature space: log f starts at 1 and halves when the histogram is flat
    (min > 80% of the mean), stopping at log f_fin.
  - Lifted rule: propose r+v, flip v on rejection, with ℓ = M/2 attempts per step and a WL update
    after every attempt.
  - Convergence time is measured through the production round-trip time tau_RT as a function of
    t_WLST (Eq 20).
  - They benchmark against NOD-TI (Eqs 17–19), which stops when the relative change < r_tol.

## Things I noticed, to raise only when relevant (don't fix unasked)

- CLAUDE.md is slightly stale: the test file is `tests/test_sweeps.py`, not `test_sweep.py`.
  `test.csv` and `scripts/test.ipynb` don't exist; they are gitignored, and the notebook now
  lives in `learning/`.
- README layout doesn't mention `references/` or the tempering work.
- The `rate` sweep loop is duplicated in `metropolis`, `reversible_tempering` and
  `nonreversible_tempering`, and so is the input validation in the two tempering functions.
  Possible sibling helper, but that is Hubert's call.
- `nonreversible_tempering` defines closures that read `R`, which is assigned later in the body.
  That works at call time but is fragile to read.
- Indentation of the `metropolis_kernel(` call inside the tempering functions is over-indented,
  and that line exceeds 100 chars. Ruff passes because E501 isn't selected.
- `np.empty((rate), …)`: `(rate)` is not a tuple, just parentheses. Harmless, and a good idiom
  to explain.
