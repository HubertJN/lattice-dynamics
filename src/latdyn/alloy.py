"""An alloy read from a TOML file: elements, composition and pair energies.

The file describes a material, not a run: which elements, in what proportion, on which
lattice, with what pair energies. Lattice size, temperature schedule and sweep counts
stay on the command line.

Pair energies are meV per bond and the matrix is indexed by position in `elements`, so
`V[i, j]` is the energy of a bond between `elements[i]` and `elements[j]`.

One table is given per coordination shell, shell 1 being nearest neighbour. Shells must
be given contiguously from 1: if an interaction vanishes at some distance, write an
explicit matrix of zeros so that it is visible in the file.

See `alloys/` for examples.
"""

import tomllib
from dataclasses import dataclass

import numpy as np

from latdyn import lattice as lattice_module

# `species` is int8, so this is the hard ceiling on the number of elements.
MAX_SPECIES = 127

SYMMETRY_TOL = 1e-9
COMPOSITION_TOL = 1e-9


@dataclass(frozen=True)
class Alloy:
    """A validated alloy definition.

    Attributes
    ----------
    name : str
    elements : tuple of str
        Row and column order of every pair matrix.
    composition : numpy.ndarray, shape (n,)
        Requested atom fractions, summing to 1.
    lattice : str
        The lattice these energies were derived for.
    shells : dict of {int: numpy.ndarray}
        1-based shell index -> (n, n) symmetric matrix of meV per bond.
    units : str
        Energy unit declared in the file; always "meV" at present.
    path : str
        Where this came from, for provenance in output files.
    """

    name: str
    elements: tuple
    composition: np.ndarray
    lattice: str
    shells: dict
    units: str
    path: str

    @property
    def n_species(self):
        """Number of elements."""
        return len(self.elements)

    @property
    def n_shells(self):
        """Number of coordination shells the interactions cover."""
        return len(self.shells)

    def pair_matrices(self):
        """Return the pair energies as one (n_shells, n, n) array in shell order.

        This is the form latdyn.hamiltonian expects, indexed by the 0-based
        `shell_of_column` from latdyn.lattice.shell_neighbours.

        Returns
        -------
        numpy.ndarray, shape (n_shells, n, n)
        """
        return np.stack([self.shells[shell] for shell in sorted(self.shells)])

    def pair_matrix(self, shell=1):
        """Return the (n, n) pair-energy matrix for one shell, in meV per bond.

        Parameters
        ----------
        shell : int
            Coordination shell, 1 being nearest neighbour.

        Returns
        -------
        numpy.ndarray, shape (n, n)
        """
        if shell not in self.shells:
            raise KeyError(
                f"{self.path}: no interactions given for shell {shell}; "
                f"have {sorted(self.shells)}"
            )

        return self.shells[shell]

    def initial_species(self, n_sites, rng):
        """Return a random configuration with the composition realised as exactly as
        `n_sites` allows.

        Atom fractions rarely divide a lattice exactly, so the counts are rounded by
        largest remainder: every element gets `floor(f * n_sites)` sites, and the
        leftover sites go to the elements with the largest fractional parts. The counts
        therefore sum to exactly `n_sites`, which `round(f * n_sites)` per element does
        not guarantee.

        Parameters
        ----------
        n_sites : int
        rng : numpy.random.Generator

        Returns
        -------
        numpy.ndarray of int8, shape (n_sites,)
            Species index per site, shuffled.
        """
        exact = self.composition * n_sites
        counts = np.floor(exact).astype(np.int64)
        leftover = n_sites - int(counts.sum())
        if leftover > 0:
            # Hand out the remaining sites to the largest fractional parts.
            order = np.argsort(-(exact - counts), kind="stable")
            counts[order[:leftover]] += 1

        species = np.repeat(np.arange(self.n_species, dtype=np.int8), counts)
        rng.shuffle(species)

        return species

    def realised_composition(self, species):
        """Return the atom fractions actually present in a configuration.

        Differs from `composition` by up to one atom per element on a lattice the
        requested fractions do not divide exactly, so it is what output files should
        record.

        Parameters
        ----------
        species : numpy.ndarray of int

        Returns
        -------
        numpy.ndarray, shape (n,)
        """
        return np.bincount(species, minlength=self.n_species) / species.shape[0]

    def provenance(self, species=None):
        """Return the fields an output file should record to identify this alloy.

        Parameters
        ----------
        species : numpy.ndarray of int, optional
            If given, the realised composition is included alongside the requested one,
            since the two differ on a lattice the fractions do not divide exactly.

        Returns
        -------
        dict
        """
        fields = {
            "alloy_file": self.path,
            "alloy_name": self.name,
            "elements": " ".join(self.elements),
            "composition_requested": " ".join(f"{x:.6g}" for x in self.composition),
        }
        if species is not None:
            fields["composition_realised"] = " ".join(
                f"{x:.6g}" for x in self.realised_composition(species)
            )
        fields["alloy_lattice"] = self.lattice
        fields["n_shells"] = self.n_shells

        return fields


def describe_run(alloy, lengths, shell_table):
    """Return two lines describing the lattice, the atom count and the shells.

    The number of atoms is not `prod(lengths)` once a lattice has more than one site per
    cell, so both scripts print this before starting. A third line appears if the box is
    too small for the interaction range, since that is easy to miss in a stderr warning.

    Parameters
    ----------
    alloy : Alloy
    lengths : sequence of int
        Number of cells along x, y and z.
    shell_table : latdyn.lattice.ShellTable

    Returns
    -------
    str
    """
    Lx, Ly, Lz = lengths
    n_sites = shell_table.table.shape[0]
    shells = ", ".join(
        f"d = {d:.4f} (z = {z})"
        for d, z in zip(shell_table.shell_distances, shell_table.shell_sizes)
    )
    elements = "-".join(alloy.elements)

    lines = [
        (f"{elements} on {alloy.lattice}, {shell_table.n_basis} site(s)/cell, "
         f"{Lx} x {Ly} x {Lz} cells -> {n_sites} atoms"),
        f"{alloy.n_shells} interaction shell(s): {shells}",
    ]
    if shell_table.warning is not None:
        lines.append(f"WARNING: {shell_table.warning}")

    return "\n".join(lines)


def _require(table, key, where, path):
    """Return table[key], or raise ValueError naming the file and the missing field."""
    if key not in table:
        raise ValueError(f"{path}: missing '{key}' in [{where}]")

    return table[key]


def load_alloy(path):
    """Read and validate an alloy TOML file.

    Parameters
    ----------
    path : str or pathlib.Path

    Returns
    -------
    Alloy

    Raises
    ------
    ValueError
        On any malformed or inconsistent field, naming the file and the field.
    NotImplementedError
        If the file declares a lattice latdyn cannot build yet.
    """
    path = str(path)
    with open(path, "rb") as f:
        doc = tomllib.load(f)

    alloy = doc.get("alloy")
    if alloy is None:
        raise ValueError(f"{path}: missing the [alloy] table")
    interactions = doc.get("interactions")
    if interactions is None:
        raise ValueError(f"{path}: missing the [interactions] table")

    elements = tuple(_require(alloy, "elements", "alloy", path))
    if not elements:
        raise ValueError(f"{path}: 'elements' is empty")
    if len(set(elements)) != len(elements):
        raise ValueError(f"{path}: 'elements' has repeated entries: {elements}")
    if len(elements) > MAX_SPECIES:
        raise ValueError(f"{path}: {len(elements)} elements exceeds the limit of {MAX_SPECIES}")
    n = len(elements)

    composition = np.asarray(_require(alloy, "composition", "alloy", path), dtype=float)
    if composition.shape != (n,):
        raise ValueError(
            f"{path}: 'composition' has {composition.shape[0]} entries "
            f"but there are {n} elements"
        )
    if np.any(composition < 0):
        raise ValueError(f"{path}: 'composition' has negative entries: {composition}")
    if abs(composition.sum() - 1.0) > COMPOSITION_TOL:
        raise ValueError(f"{path}: 'composition' sums to {composition.sum()}, not 1")

    lattice = _require(alloy, "lattice", "alloy", path)
    if lattice not in lattice_module.LATTICES:
        raise ValueError(
            f"{path}: unknown lattice {lattice!r}, expected one of "
            f"{tuple(lattice_module.LATTICES)}"
        )

    units = interactions.get("units", "meV")
    if units != "meV":
        raise ValueError(f"{path}: 'units' must be 'meV', got {units!r}")

    shell_tables = interactions.get("shells")
    if not shell_tables:
        raise ValueError(f"{path}: no [[interactions.shells]] entries")

    shells = {}
    for entry in shell_tables:
        index = _require(entry, "shell", "interactions.shells", path)
        if not isinstance(index, int) or index < 1:
            raise ValueError(f"{path}: shell index must be an integer >= 1, got {index!r}")
        if index in shells:
            raise ValueError(f"{path}: shell {index} is given more than once")

        V = np.asarray(_require(entry, "V", "interactions.shells", path), dtype=float)
        if V.shape != (n, n):
            raise ValueError(
                f"{path}: shell {index} matrix has shape {V.shape}, expected ({n}, {n}) "
                f"for elements {elements}"
            )
        if not np.all(np.isfinite(V)):
            raise ValueError(f"{path}: shell {index} matrix has non-finite entries")
        if not np.allclose(V, V.T, atol=SYMMETRY_TOL):
            raise ValueError(
                f"{path}: shell {index} matrix is not symmetric; V[i, j] is the energy "
                "of one bond and cannot depend on which end you read it from"
            )

        shells[index] = V

    if sorted(shells) != list(range(1, len(shells) + 1)):
        raise ValueError(
            f"{path}: shells {sorted(shells)} are not contiguous from 1. Give every "
            "shell up to the furthest one you need, using a matrix of zeros where an "
            "interaction vanishes."
        )

    return Alloy(
        name=alloy.get("name", ""),
        elements=elements,
        composition=composition,
        lattice=lattice,
        shells=shells,
        units=units,
        path=path,
    )
