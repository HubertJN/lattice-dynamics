"""latdyn: fixed-lattice Monte Carlo.

Modules
-------
lattice      geometry: site indexing and neighbour tables
alloy        alloy definitions loaded from TOML files
hamiltonian  pair-interaction energy and swap energy changes
moves        swap proposals (any pair, nearest neighbour)
sweep        Metropolis sweep over swap moves
observables  per-site energy
analysis     autocorrelation and integrated autocorrelation time
units        unit conversions (temperature in kelvin to beta)
"""

__version__ = "0.1.0"
