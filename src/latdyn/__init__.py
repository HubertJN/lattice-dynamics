"""latdyn: fixed-lattice Monte Carlo.

Modules
-------
lattice      geometry: site indexing and neighbour tables
hamiltonian  Pair-interaction energy and swap energy changes
moves        swap proposals (any pair, nearest neighbour)
sweep        Metropolis sweep over swap moves
observables  per-site energy
analysis     autocorrelation and integrated autocorrelation time
"""

__version__ = "0.1.0"
