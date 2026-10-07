"""Physical units and the one conversion the simulation needs.

Convention
----------
- Pair energies in `V` are meV per BOND, not per atom.
- Temperatures are Kelvin.
- `total_energy` sums bond energies, so it returns meV, and `energy_per_site` returns
  meV per atom (one atom per site).

The simulation core is unit-agnostic: `latdyn.sweep` and `latdyn.hamiltonian` take
`beta` and `V` as bare numbers and never consult this module. Conversion happens once,
at the boundary where a temperature in Kelvin is turned into a `beta`.
"""

# CODATA: k_B = 8.617333262e-5 eV/K.
K_B = 8.617333262e-2
"""Boltzmann constant in meV/K."""


def beta_from_kelvin(T_kelvin):
    """Return the inverse temperature in 1/meV for a temperature in Kelvin.

    Parameters
    ----------
    T_kelvin : float
        Temperature in Kelvin. Must be positive.

    Returns
    -------
    float
        1 / (k_B * T), in 1/meV, ready to pass to latdyn.sweep.sweep.
    """
    if T_kelvin <= 0:
        raise ValueError(f"Temperature must be positive, got {T_kelvin} K")

    return 1.0 / (K_B * T_kelvin)
