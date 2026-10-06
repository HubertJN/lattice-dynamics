# lattice-dynamics

This project aims to create a modular, clean implementation of fixed lattice dynamics. The project will build toward a fully implementation of simple cubic, fcc, and bcc lattices with easily interchangable Hamiltonians and dynamics.

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Layout

- `src/latdyn/` - the library: `lattice`, `ising`, `metropolis`, `observables`, `analysis`
- `scripts/` - programs you run, e.g. `run_metropolis.py`
- `tests/` - pytest tests, one file per module
- `learning/` - self-study notebooks
