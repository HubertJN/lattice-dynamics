# lattice-dynamics

This project aims to create a modular, clean implementation of fixed lattice dynamics. The project will build toward a full implementation of simple cubic, fcc, and bcc lattices with easily interchangeable Hamiltonians and dynamics.

## Setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Layout

- `src/latdyn/` - the library
- `scripts/` - programs you run
- `alloys/` - example alloy definitions (TOML)
- `tests/` - pytest tests
- `learning/` - self-study notebooks
