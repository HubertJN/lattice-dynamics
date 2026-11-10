"""latdyn: fixed-lattice Monte Carlo.

Modules
-------
lattice      geometry: site indexing and neighbour tables
alloy        alloy definitions loaded from TOML files
hamiltonian  pair-interaction energy and swap energy changes
dynamics     swap or flip dynamics: move proposals, energy change, and checks they fit
sweeps       sweep algorithms over a Dynamics: metropolis
observables  per-site energy
analysis     autocorrelation and integrated autocorrelation time
units        unit conversions (temperature in kelvin to beta)
"""

__version__ = "0.1.0"
