"""latdyn: fixed-lattice Monte Carlo.

Modules
-------
lattice      geometry: site indexing and neighbour tables
alloy        alloy definitions loaded from TOML files
hamiltonian  pair-interaction energy and swap energy changes
model        geometry, pair energies and swap or flip dynamics, with checks they fit
sweeps       sweep algorithms over a Model: metropolis, Wang-Landau, reversible and
             nonreversible tempering
callers      run loops over the sweeps: Metropolis, annealing, tempering and Wang-Landau
             trajectories, Wang-Landau density of states
production   production Wang-Landau with parallel walkers sharing statistics: annealing
             pre-stage, bin width, density of states and flat-histogram samples
weights      estimators of the tempering weights g_r: thermodynamic integration, Wang-Landau
observables  per-site energy
analysis     autocorrelation and integrated autocorrelation time
units        unit conversions (temperature in kelvin to beta)
"""

__version__ = "0.1.0"
