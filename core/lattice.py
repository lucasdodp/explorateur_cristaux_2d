"""v1 Crystal: honeycomb lattice, reciprocal lattice, Brillouin zone, diffraction.

Equations and hypotheses: docs/v1-cristal.md.
References: Kittel, Introduction to Solid State Physics, ch. 1-2.

Conventions (SI units, 2D vectors as NumPy arrays of shape (2,)):
    a1 = a (1, 0),  a2 = a (1/2, sqrt(3)/2)        hexagonal Bravais lattice
    tau_A = (0, 0),  tau_B = (a1 + a2) / 3          two-site basis
    a_i . b_j = 2 pi delta_ij                         reciprocal lattice
"""

from dataclasses import dataclass

import numpy as np


def _read_only(array):
    """Return a copy of `array` that cannot be modified by mistake."""
    array = np.array(array)
    array.setflags(write=False)
    return array


# ---------------------------------------------------------------------------
# Direct and reciprocal lattice
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Lattice:
    """Honeycomb lattice = hexagonal Bravais lattice + two-site basis.

    a: lattice constant (m).
    a1, a2: primitive vectors (m).
    basis: positions of sites A and B in the unit cell, shape (2, 2) (m).
    b1, b2: reciprocal primitive vectors (1/m), a_i . b_j = 2 pi delta_ij.
    """

    a: float
    a1: np.ndarray
    a2: np.ndarray
    basis: np.ndarray
    b1: np.ndarray
    b2: np.ndarray


def reciprocal_vectors(a1, a2):
    """Reciprocal primitive vectors (b1, b2) of a 2D lattice.

    Condition: a_i . b_j = 2 pi delta_ij. With the a_i as the rows of a
    matrix A and the b_j as the rows of B, this reads A B^T = 2 pi I,
    so B = 2 pi (A^-1)^T. Same result as Kittel's formula
    b1 = 2 pi (a2 x a3) / (a1 . a2 x a3) with a3 = z.
    """
    A = np.array([a1, a2], dtype=float)
    B = 2 * np.pi * np.linalg.inv(A).T
    return B[0], B[1]


def honeycomb_lattice(a):
    """Honeycomb lattice of lattice constant `a` (m)."""
    a1 = a * np.array([1.0, 0.0])
    a2 = a * np.array([0.5, np.sqrt(3) / 2])
    tau_a = np.zeros(2)
    tau_b = (a1 + a2) / 3  # centre of the triangle (0, a1, a2)
    b1, b2 = reciprocal_vectors(a1, a2)
    return Lattice(
        a=float(a),
        a1=_read_only(a1),
        a2=_read_only(a2),
        basis=_read_only([tau_a, tau_b]),
        b1=_read_only(b1),
        b2=_read_only(b2),
    )


def cell_area(lattice):
    """Area of the primitive cell |a1 x a2| (m^2): sqrt(3)/2 a^2 here."""
    a1, a2 = lattice.a1, lattice.a2
    return abs(a1[0] * a2[1] - a1[1] * a2[0])


def nearest_neighbor_vectors(lattice):
    """The three vectors from an A site to its nearest B sites, shape (3, 2).

    The B neighbours of the A site at the origin are tau_B, tau_B - a1 and
    tau_B - a2; all three have length a / sqrt(3).
    """
    tau_b = lattice.basis[1]
    return np.array([tau_b, tau_b - lattice.a1, tau_b - lattice.a2])


# ---------------------------------------------------------------------------
# Real-space crystal (for display)
# ---------------------------------------------------------------------------

def atom_positions(lattice, n_cells):
    """Positions of the atoms of a patch of (2 n_cells + 1)^2 unit cells.

    Returns (positions, sublattice): positions has shape (N, 2) in m;
    sublattice[i] is 0 for an A site and 1 for a B site.
    """
    n = np.arange(-n_cells, n_cells + 1)
    n1, n2 = np.meshgrid(n, n, indexing="ij")
    # Lattice points R = n1 a1 + n2 a2, shape (M, 2)
    R = np.outer(n1.ravel(), lattice.a1) + np.outer(n2.ravel(), lattice.a2)
    positions = np.concatenate([R + lattice.basis[0], R + lattice.basis[1]])
    sublattice = np.repeat([0, 1], len(R))
    return positions, sublattice


def bond_segments(lattice, n_cells):
    """Nearest-neighbour bonds of the same patch, shape (N, 2, 2) in m.

    Each bond goes from an A site to one of its three B neighbours.
    Bonds to atoms just outside the patch are kept (they show the edges).
    """
    positions, sublattice = atom_positions(lattice, n_cells)
    a_sites = positions[sublattice == 0]
    deltas = nearest_neighbor_vectors(lattice)
    starts = np.repeat(a_sites, 3, axis=0)
    ends = starts + np.tile(deltas, (len(a_sites), 1))
    return np.stack([starts, ends], axis=1)


# ---------------------------------------------------------------------------
# Brillouin zone
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BrillouinZone:
    """First Brillouin zone of the hexagonal lattice (a hexagon), in 1/m.

    vertices: the six corners, alternately K and K' points, shape (6, 2).
    gamma, k, k_prime, m: high-symmetry points.
    """

    vertices: np.ndarray
    gamma: np.ndarray
    k: np.ndarray
    k_prime: np.ndarray
    m: np.ndarray


def brillouin_zone(lattice):
    """First Brillouin zone: Wigner-Seitz cell of the reciprocal lattice.

    For the hexagonal lattice it is a regular hexagon.
    K = (2 b1 + b2) / 3 is a corner: |Gamma K| = 4 pi / (3 a).
    M = b1 / 2 is the middle of an edge: |Gamma M| = |b1| / 2 = 2 pi / (sqrt(3) a).
    The other corners follow by rotations of 60 degrees.
    """
    b1, b2 = lattice.b1, lattice.b2
    k = (2 * b1 + b2) / 3
    angles = np.deg2rad(60 * np.arange(6))
    rotations = np.array([[np.cos(angles), -np.sin(angles)],
                          [np.sin(angles), np.cos(angles)]])  # (2, 2, 6)
    vertices = np.einsum("ijn,j->ni", rotations, k)
    return BrillouinZone(
        vertices=_read_only(vertices),
        gamma=_read_only([0.0, 0.0]),
        k=_read_only(k),
        k_prime=_read_only(-k),
        m=_read_only(b1 / 2),
    )


@dataclass(frozen=True)
class KPath:
    """Wave vectors along straight segments joining high-symmetry points.

    k_points: shape (n, 2), in 1/m.
    distance: length travelled along the path at each point, shape (n,), in
        1/m (horizontal axis of a dispersion plot, used by v2 and v3).
    tick_distances, tick_labels: position and name of each high-symmetry point.
    """

    k_points: np.ndarray
    distance: np.ndarray
    tick_distances: np.ndarray
    tick_labels: tuple


def uniform_k_grid(lattice, n_grid):
    """n_grid x n_grid wave vectors filling one cell of the reciprocal lattice.

    k = (i + 1/2)/n b1 + (j + 1/2)/n b2: a regular grid shifted by half a
    step, so that Gamma is not sampled. Every k-point stands for the same area
    of the Brillouin zone: sums over the zone become averages over the grid
    (v2 heat capacity, v3 density of states). Shape (n_grid**2, 2), in 1/m.
    """
    u = (np.arange(n_grid) + 0.5) / n_grid
    u1, u2 = np.meshgrid(u, u, indexing="ij")
    return np.outer(u1.ravel(), lattice.b1) + np.outer(u2.ravel(), lattice.b2)


def k_path(points, labels, n_per_segment=100):
    """Path through `points` (2D vectors), n_per_segment steps per segment.

    Example: k_path([bz.gamma, bz.m, bz.k, bz.gamma], ("Γ", "M", "K", "Γ")).
    """
    points = np.asarray(points, dtype=float)
    steps = np.linspace(0, 1, n_per_segment, endpoint=False)[:, np.newaxis]
    segments = [start + steps * (end - start) for start, end in zip(points[:-1], points[1:])]
    k = np.vstack(segments + [points[-1:]])
    distance = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(k, axis=0), axis=1))])
    ticks = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    return KPath(_read_only(k), _read_only(distance), _read_only(ticks), tuple(labels))


# ---------------------------------------------------------------------------
# Diffraction
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DiffractionPattern:
    """Diffraction spots of a 2D crystal at normal incidence.

    hk: Miller indices (h, k) of each spot, G = h b1 + k b2, shape (N, 2).
    g_vectors: G in 1/m, shape (N, 2).
    d_spacings: 2 pi / |G| in m, shape (N,).
    intensities: |S(G)|^2 normalised to the strongest spot, shape (N,).
    """

    hk: np.ndarray
    g_vectors: np.ndarray
    d_spacings: np.ndarray
    intensities: np.ndarray


def structure_factor(g_vectors, basis, form_factors):
    """Structure factor S(G) = sum_j f_j exp(-i G . tau_j), shape (N,) complex.

    g_vectors: shape (N, 2); basis: shape (n_sites, 2); form_factors: (n_sites,).
    """
    phases = np.exp(-1j * g_vectors @ basis.T)  # (N, n_sites)
    return phases @ np.asarray(form_factors, dtype=float)


def diffraction_pattern(lattice, form_factors, g_max):
    """Spots G = h b1 + k b2 with 0 < |G| <= g_max (1/m).

    Laue condition: a spot appears when the change of wave vector equals a
    reciprocal lattice vector, k' - k = G. For a 2D crystal at normal
    incidence only the in-plane component must match, so the pattern seen
    on the screen is the reciprocal lattice itself.
    Intensity (kinematic approximation): I(G) proportional to |S(G)|^2.
    """
    b_min = min(np.linalg.norm(lattice.b1), np.linalg.norm(lattice.b2))
    # |G| >= (sqrt(3)/2) b_min max(|h|, |k|) for the hexagonal lattice,
    # so this range of indices contains every spot with |G| <= g_max.
    n_max = int(np.ceil(2 * g_max / (np.sqrt(3) * b_min)))
    n = np.arange(-n_max, n_max + 1)
    h, k = np.meshgrid(n, n, indexing="ij")
    hk = np.column_stack([h.ravel(), k.ravel()])
    g = np.outer(hk[:, 0], lattice.b1) + np.outer(hk[:, 1], lattice.b2)
    g_norm = np.linalg.norm(g, axis=1)
    keep = (g_norm > 0) & (g_norm <= g_max * (1 + 1e-9))
    hk, g, g_norm = hk[keep], g[keep], g_norm[keep]

    intensity = np.abs(structure_factor(g, lattice.basis, form_factors)) ** 2
    return DiffractionPattern(
        hk=_read_only(hk),
        g_vectors=_read_only(g),
        d_spacings=_read_only(2 * np.pi / g_norm),
        intensities=_read_only(intensity / intensity.max()),
    )
