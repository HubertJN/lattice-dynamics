"""Lattice geometry with periodic boundaries.

A structure is a cell matrix plus a set of fractional basis positions. Simple cubic, bcc
and fcc all use the conventional cubic cell, with 1, 2 and 4 sites in it respectively, so
the simulation box stays a cube and ordered superstructures such as B2, L1_2 and L1_0 are
commensurate with any integer number of cells.

Knows only which site neighbours which, and at what distance. Knows nothing about species
or energies.

Conventions
-----------
- The box is Lx x Ly x Lz CELLS, so N = n_basis * Lx * Ly * Lz SITES.
- A site is a cell (x, y, z) plus a basis index b; its flat index is
  ((x * Ly + y) * Lz + z) * n_basis + b, with each cell coordinate wrapped periodically.
- The Cartesian displacement from basis atom b to basis atom b' in a cell offset dn is
  (dn + f_b' - f_b) @ cell. It depends only on the cell *difference*, which is why one
  neighbour table serves every cell.
- Neighbours are grouped into shells of equal distance, shell 1 being nearest neighbour.
  Columns of the table are ordered shell by shell; `shell_of_column` gives the 0-based
  shell of each column, so the alloy file's `shell = 1` indexes V[0].
- Distances are used only to sort neighbours into shells. The lattice parameter never
  enters the energy, so `cell` is in units of the cubic lattice constant.
- A box with L >= 2 * max|dn| + 1 on every axis reaches each neighbour by exactly one
  offset; shells 1-3 of a cubic lattice need L >= 3. Smaller boxes are allowed but warn,
  because an atom then interacts with periodic images of itself: some bonds are counted
  more than once, and in a very small box an atom becomes its own neighbour. The energy
  stays self-consistent either way, so a run is reproducible, but it samples a
  Hamiltonian with over-weighted bonds rather than the one the pair energies describe.
"""

import warnings
from typing import NamedTuple

import numpy as np

# Lattice name -> (cell matrix with the cell vectors as rows, fractional basis positions).
LATTICES = {
    "cubic": (np.eye(3), np.array([[0.0, 0.0, 0.0]])),
    "bcc": (np.eye(3), np.array([[0.0, 0.0, 0.0],
                                 [0.5, 0.5, 0.5]])),
    "fcc": (np.eye(3), np.array([[0.0, 0.0, 0.0],
                                 [0.0, 0.5, 0.5],
                                 [0.5, 0.0, 0.5],
                                 [0.5, 0.5, 0.0]])),
}

# Relative tolerance for deciding that two neighbour distances belong to the same shell.
# For the lattices above every squared distance is an exact multiple of 0.25, so shells
# are separated by wide exact gaps and this is only insurance.
SHELL_TOL = 1e-9


class ShellTable(NamedTuple):
    """Neighbour table for one or more coordination shells.

    Attributes
    ----------
    table : numpy.ndarray of int64, shape (N, z_total)
        Row i holds the neighbours of site i, ordered shell by shell.
    shell_of_column : numpy.ndarray of int64, shape (z_total,)
        The 0-based shell each column belongs to, for indexing a (n_shells, n, n) V.
    shell_sizes : numpy.ndarray of int64, shape (n_shells,)
        Coordination number of each shell.
    shell_distances : numpy.ndarray, shape (n_shells,)
        Neighbour distance of each shell, in units of the cubic lattice constant.
    n_basis : int
        Sites per cell.
    warning : str or None
        Set when the box is too small for the interaction range, describing what is
        over-counted. None when every neighbour is reached by exactly one offset.
    """

    table: np.ndarray
    shell_of_column: np.ndarray
    shell_sizes: np.ndarray
    shell_distances: np.ndarray
    n_basis: int
    warning: str = None


def site_index(x, y, z, Lx, Ly, Lz, b=0, n_basis=1):
    """Return the flat index of basis atom b in cell (x, y, z), wrapping the cell.

    Parameters
    ----------
    x, y, z : int
        Cell coordinates; may be outside [0, L) along each axis and are wrapped.
    Lx, Ly, Lz : int
        Number of cells along x, y and z.
    b : int
        Basis index within the cell.
    n_basis : int
        Sites per cell.

    Returns
    -------
    int
    """
    x = x % Lx
    y = y % Ly
    z = z % Lz

    return ((x * Ly + y) * Lz + z) * n_basis + b


def structure(name):
    """Return (cell, basis) for a named lattice.

    Parameters
    ----------
    name : str
        A key of LATTICES.

    Returns
    -------
    tuple of numpy.ndarray
        The 3x3 cell matrix and the (n_basis, 3) fractional basis positions.
    """
    if name not in LATTICES:
        raise ValueError(f"unknown lattice {name!r}, expected one of {tuple(LATTICES)}")

    cell, basis = LATTICES[name]

    return cell, basis


def _offset_sort_key(entry):
    """Order the offsets within a shell: by axis, positive before negative.

    For shell 1 of a simple cubic lattice this yields +x, -x, +y, -y, +z, -z, the order
    `cubic_neighbours` has always returned, which keeps seeded runs from before the shell
    rewrite reproducible. For any other shell it is simply a deterministic order.
    """
    dn, bp = entry
    first = next((axis for axis, c in enumerate(dn) if c != 0), 3)
    sign = 0 if first == 3 else -(1 if dn[first] > 0 else -1)

    return (first, sign, dn, bp)


def _group_by_distance(squared):
    """Return the distinct squared distances, clustered within SHELL_TOL and sorted."""
    distinct = []
    for d2 in sorted(squared):
        if not distinct or d2 - distinct[-1] > SHELL_TOL * max(d2, 1.0):
            distinct.append(d2)

    return distinct


def shell_offsets(cell, basis, n_shells):
    """Return the neighbour offsets of each basis atom, grouped into shells.

    Parameters
    ----------
    cell : numpy.ndarray, shape (3, 3)
        Cell vectors as rows.
    basis : numpy.ndarray, shape (n_basis, 3)
        Fractional positions within the cell.
    n_shells : int
        Number of shells to return, counting from nearest neighbour.

    Returns
    -------
    tuple
        (offsets, shell_sizes, shell_distances). offsets[b] is a list of
        (dn, b_prime) for basis atom b, ordered shell by shell; shell_sizes and
        shell_distances describe the shells and are common to every basis atom.

    Raises
    ------
    ValueError
        If the basis atoms do not all see the same shell structure, which the
        single shared `shell_of_column` relies on.
    """
    if n_shells < 1:
        raise ValueError(f"n_shells must be at least 1, got {n_shells}")

    n_basis = basis.shape[0]
    radius = 1
    while True:
        # A shell is only trustworthy if it lies strictly inside the search box, since a
        # larger radius could still contribute to it.
        safe = radius * min(np.linalg.norm(v) for v in cell)
        per_basis, sizes, distances = [], None, None
        complete = True

        for b in range(n_basis):
            found = {}
            for n1 in range(-radius, radius + 1):
                for n2 in range(-radius, radius + 1):
                    for n3 in range(-radius, radius + 1):
                        for bp in range(n_basis):
                            dn = np.array([n1, n2, n3], dtype=float)
                            d = (dn + basis[bp] - basis[b]) @ cell
                            d2 = float(d @ d)
                            if d2 > SHELL_TOL:
                                found.setdefault(d2, []).append(((n1, n2, n3), bp))

            keys = [d2 for d2 in _group_by_distance(found) if d2 < safe * safe]
            if len(keys) < n_shells:
                complete = False
                break

            keys = keys[:n_shells]
            grouped = []
            for key in keys:
                # Collect every offset whose distance matches this shell.
                members = []
                for d2, entries in found.items():
                    if abs(d2 - key) <= SHELL_TOL * max(key, 1.0):
                        members += entries
                grouped.append(sorted(members, key=_offset_sort_key))

            b_sizes = [len(g) for g in grouped]
            if sizes is None:
                sizes, distances = b_sizes, [k**0.5 for k in keys]
            elif b_sizes != sizes:
                raise ValueError(
                    f"basis atom {b} has shell sizes {b_sizes} but basis atom 0 has "
                    f"{sizes}; only lattices whose sites are all equivalent are supported"
                )
            per_basis.append([entry for g in grouped for entry in g])

        if complete:
            return (per_basis,
                    np.array(sizes, dtype=np.int64),
                    np.array(distances, dtype=float))

        radius += 1
        if radius > 8:
            raise ValueError(f"could not resolve {n_shells} shells within a radius of 8 cells")


def _fit_warning(lengths, offsets, n_shells):
    """Return a warning about periodic self-interaction, or None if the box is big enough.

    A neighbour `reach` cells away is reached by exactly one offset only when every axis
    has at least 2 * reach + 1 cells. In a smaller box an atom interacts with periodic
    images of itself: some bonds are counted more than once, and once an offset wraps to
    zero an atom becomes its own neighbour. Both are allowed, since a small box is often
    what you have; the energy remains self-consistent and the run reproducible, but it is
    not the Hamiltonian the pair energies describe.
    """
    reach = max(max(abs(c) for c in dn) for per_b in offsets for dn, _ in per_b)
    needed = 2 * reach + 1
    small = [(axis, length) for axis, length in zip("xyz", lengths) if length < needed]
    if not small:
        return None

    axes = ", ".join(f"L{axis} = {length}" for axis, length in small)
    # An offset wraps onto the site itself once a length divides it.
    self_bonded = any(
        length <= reach and any(
            c % length == 0 and c != 0
            for per_b in offsets for dn, _ in per_b for c in (dn[axis_index],)
        )
        for axis_index, (axis, length) in enumerate(small)
    )
    detail = (
        " Some atoms are their own neighbours, so part of the interaction is a constant "
        "self-energy that no swap can change."
        if self_bonded else
        " No atom is its own neighbour, but some pairs are bonded through more than one "
        "periodic image, so those interactions are over-weighted."
    )

    return (
        f"box is smaller than the interaction range of {n_shells} shell(s): {axes}, "
        f"but reaching {reach} cell(s) needs at least {needed} per axis. Atoms interact "
        f"with periodic images of themselves.{detail} The energy stays self-consistent, "
        f"so the run is reproducible, but it is not the Hamiltonian the pair energies "
        f"describe."
    )


def shell_neighbours(lengths, n_shells=1, name="cubic"):
    """Build the neighbour table of a periodic lattice for one or more shells.

    Parameters
    ----------
    lengths : sequence of int
        Number of cells along x, y and z.
    n_shells : int
        Number of coordination shells to include.
    name : str
        A key of LATTICES.

    Returns
    -------
    ShellTable
        Its `warning` is set if the box is too small for the interaction range, which is
        permitted but changes the Hamiltonian being sampled.

    Warns
    -----
    UserWarning
        If any axis has fewer than 2 * max|dn| + 1 cells.
    """
    Lx, Ly, Lz = (int(length) for length in lengths)
    cell, basis = structure(name)
    offsets, shell_sizes, shell_distances = shell_offsets(cell, basis, n_shells)
    warning = _fit_warning((Lx, Ly, Lz), offsets, n_shells)
    if warning is not None:
        warnings.warn(warning, stacklevel=2)

    n_basis = basis.shape[0]
    n_sites = n_basis * Lx * Ly * Lz
    z_total = int(shell_sizes.sum())
    table = np.empty((n_sites, z_total), dtype=np.int64)
    shell_of_column = np.concatenate(
        [np.full(size, shell, dtype=np.int64) for shell, size in enumerate(shell_sizes)]
    )

    for x in range(Lx):
        for y in range(Ly):
            for z in range(Lz):
                for b in range(n_basis):
                    i = site_index(x, y, z, Lx, Ly, Lz, b, n_basis)
                    for column, ((dx, dy, dz), bp) in enumerate(offsets[b]):
                        table[i, column] = site_index(
                            x + dx, y + dy, z + dz, Lx, Ly, Lz, bp, n_basis
                        )

    return ShellTable(table, shell_of_column, shell_sizes, shell_distances, n_basis,
                      warning)


def cubic_neighbours(Lx, Ly, Lz):
    """Build the nearest-neighbour table of a periodic simple cubic lattice.

    Parameters
    ----------
    Lx, Ly, Lz : int
        Lengths along x, y and z.

    Returns
    -------
    numpy.ndarray of int, shape (Lx * Ly * Lz, 6)
        Row i holds the neighbours of site i in the order +x, -x, +y, -y, +z, -z.
    """
    return shell_neighbours((Lx, Ly, Lz), 1, "cubic").table
