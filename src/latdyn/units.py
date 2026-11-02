"""Physical units.

Convention
----------
- Pair energies in `V` are meV per bond.
- Temperatures are Kelvin.
- `total_energy` sums bond energies, so it returns meV, and `energy_per_site` returns
  meV per atom.
"""

# CODATA: k_B = 8.617333262e-5 eV/K.
K_B = 8.617333262e-2
"""Boltzmann constant in meV/K."""


def beta_from_kelvin(T_kelvin):
    """Return the inverse statistical temperature in 1/meV for T_kelvin.

    Parameters
    ----------
    T_kelvin : float
        Temperature in Kelvin. Must be positive.

    Returns
    -------
    float
    """
    if T_kelvin <= 0:
        raise ValueError(f"Temperature must be positive, got {T_kelvin} K")

    return 1.0 / (K_B * T_kelvin)
