"""Tests of core/lattice.py (v1 Crystal).

Validation criterion of v1: the diffraction spots match the published
lattice constants. The other tests check the geometry step by step.
"""

import numpy as np
import pytest

from core.lattice import (
    brillouin_zone,
    diffraction_pattern,
    honeycomb_lattice,
    k_path,
    nearest_neighbor_vectors,
    reciprocal_vectors,
    structure_factor,
    atom_positions,
    bond_segments,
)
from core.materials import GRAPHENE, MATERIALS, MOS2
from core.units import ANGSTROM

A = GRAPHENE.lattice_constant


@pytest.fixture
def lattice():
    return honeycomb_lattice(A)


# --- Direct lattice --------------------------------------------------------

def test_primitive_vectors_have_length_a_and_angle_60_degrees(lattice):
    assert np.linalg.norm(lattice.a1) == pytest.approx(A)
    assert np.linalg.norm(lattice.a2) == pytest.approx(A)
    cos_angle = lattice.a1 @ lattice.a2 / A**2
    assert np.degrees(np.arccos(cos_angle)) == pytest.approx(60)


def test_three_nearest_neighbours_at_a_over_sqrt3(lattice):
    """Graphene: a / sqrt(3) = 1.42 Å, the C-C bond length (Castro Neto 2009)."""
    deltas = nearest_neighbor_vectors(lattice)
    lengths = np.linalg.norm(deltas, axis=1)
    assert lengths == pytest.approx(np.full(3, A / np.sqrt(3)))
    assert lengths[0] / ANGSTROM == pytest.approx(1.42, abs=0.005)
    # The three bonds are 120 degrees apart, so they add up to zero.
    assert deltas.sum(axis=0) == pytest.approx([0, 0], abs=1e-20)


def test_atom_positions_and_bonds(lattice):
    positions, sublattice = atom_positions(lattice, n_cells=2)
    assert len(positions) == 2 * 5**2
    assert (sublattice == 0).sum() == (sublattice == 1).sum() == 25
    bonds = bond_segments(lattice, n_cells=2)
    assert bonds.shape == (3 * 25, 2, 2)
    bond_lengths = np.linalg.norm(bonds[:, 1] - bonds[:, 0], axis=1)
    assert bond_lengths == pytest.approx(np.full(75, A / np.sqrt(3)))


def test_result_cannot_be_modified(lattice):
    with pytest.raises(ValueError):
        lattice.a1[0] = 0.0


# --- Reciprocal lattice ----------------------------------------------------

def test_reciprocal_condition_a_dot_b_is_2pi_delta(lattice):
    """Kittel ch. 2: a_i . b_j = 2 pi delta_ij."""
    A_matrix = np.array([lattice.a1, lattice.a2])
    B_matrix = np.array([lattice.b1, lattice.b2])
    assert A_matrix @ B_matrix.T == pytest.approx(2 * np.pi * np.eye(2))


def test_reciprocal_vectors_of_a_square_lattice():
    """Simple case done by hand: square lattice of side 1 -> b = 2 pi x, 2 pi y."""
    b1, b2 = reciprocal_vectors([1.0, 0.0], [0.0, 1.0])
    assert b1 == pytest.approx([2 * np.pi, 0])
    assert b2 == pytest.approx([0, 2 * np.pi])


def test_reciprocal_lattice_is_hexagonal_and_rotated_by_30_degrees(lattice):
    b = np.linalg.norm(lattice.b1)
    assert np.linalg.norm(lattice.b2) == pytest.approx(b)
    assert b == pytest.approx(4 * np.pi / (np.sqrt(3) * A))
    cos_b = lattice.b1 @ lattice.b2 / b**2
    assert np.degrees(np.arccos(cos_b)) == pytest.approx(120)
    # Angle between a1 and the nearest reciprocal vector: 30 degrees.
    cos_ab = lattice.a1 @ lattice.b1 / (A * b)
    assert np.degrees(np.arccos(cos_ab)) == pytest.approx(30)


# --- Brillouin zone --------------------------------------------------------

def test_high_symmetry_points(lattice):
    bz = brillouin_zone(lattice)
    assert np.linalg.norm(bz.k) == pytest.approx(4 * np.pi / (3 * A))
    assert np.linalg.norm(bz.m) == pytest.approx(2 * np.pi / (np.sqrt(3) * A))
    assert bz.k_prime == pytest.approx(-bz.k)
    assert bz.gamma == pytest.approx([0, 0])


def test_brillouin_zone_is_the_wigner_seitz_cell(lattice):
    """Each corner is equidistant from Gamma and from two nearest G vectors."""
    bz = brillouin_zone(lattice)
    assert len(bz.vertices) == 6
    radius = np.linalg.norm(bz.k)
    assert np.linalg.norm(bz.vertices, axis=1) == pytest.approx(np.full(6, radius))
    # K is as far from Gamma as from b1 and from b1 + b2: it is on the
    # bisectors, so it is a corner of the Wigner-Seitz cell.
    for g in (lattice.b1, lattice.b1 + lattice.b2):
        assert np.linalg.norm(bz.k - g) == pytest.approx(radius)
    # M is the middle of the segment between two neighbouring corners.
    neighbours = bz.vertices[[0, 5]]  # corners at 0 and -60 degrees
    assert bz.m == pytest.approx(neighbours.mean(axis=0))


def test_brillouin_zone_by_brute_force(lattice):
    """Independent check: a random k is inside the hexagon of brillouin_zone
    exactly when Gamma is its nearest reciprocal lattice point."""
    bz = brillouin_zone(lattice)
    b = np.linalg.norm(lattice.b1)
    k = np.random.default_rng(0).uniform(-b, b, size=(5000, 2))
    n = np.arange(-2, 3)
    g = np.array([i * lattice.b1 + j * lattice.b2 for i in n for j in n if (i, j) != (0, 0)])
    nearest_is_gamma = np.linalg.norm(k, axis=1) < np.linalg.norm(
        k[:, None, :] - g[None, :, :], axis=2).min(axis=1)
    inside = np.ones(len(k), dtype=bool)
    for p, q in zip(bz.vertices, np.roll(bz.vertices, -1, axis=0)):  # counter-clockwise
        inside &= (q[0] - p[0]) * (k[:, 1] - p[1]) - (q[1] - p[1]) * (k[:, 0] - p[0]) > 0
    assert np.array_equal(inside, nearest_is_gamma)


def test_k_path_through_high_symmetry_points(lattice):
    bz = brillouin_zone(lattice)
    path = k_path([bz.gamma, bz.m, bz.k, bz.gamma], ("Γ", "M", "K", "Γ"), n_per_segment=50)
    assert len(path.k_points) == 3 * 50 + 1
    assert path.k_points[0] == pytest.approx(bz.gamma)
    assert path.k_points[50] == pytest.approx(bz.m)
    assert path.k_points[100] == pytest.approx(bz.k)
    assert path.k_points[-1] == pytest.approx(bz.gamma)
    lengths = [np.linalg.norm(bz.m), np.linalg.norm(bz.k - bz.m), np.linalg.norm(bz.k)]
    assert path.tick_distances == pytest.approx(np.concatenate([[0], np.cumsum(lengths)]))
    assert path.distance[-1] == pytest.approx(path.tick_distances[-1])
    assert np.all(np.diff(path.distance) > 0)


# --- Diffraction (validation criterion of v1) ------------------------------

def test_first_ring_has_six_spots_at_the_reciprocal_vector_length(lattice):
    b = np.linalg.norm(lattice.b1)
    pattern = diffraction_pattern(lattice, (6, 6), g_max=1.01 * b)
    assert len(pattern.hk) == 6
    assert np.linalg.norm(pattern.g_vectors, axis=1) == pytest.approx(np.full(6, b))


@pytest.mark.parametrize("material", MATERIALS.values(), ids=lambda m: m.name)
def test_lattice_constant_recovered_from_the_spots(material):
    """v1 criterion: the spots give back the published lattice constant.

    For the hexagonal lattice, the first ring has d_10 = sqrt(3) a / 2, so a
    "measured" lattice constant is a = 2 d_10 / sqrt(3). The second ring has
    d_11 = a / 2.
    """
    lat = honeycomb_lattice(material.lattice_constant)
    b = np.linalg.norm(lat.b1)
    pattern = diffraction_pattern(lat, material.site_atomic_numbers, g_max=1.8 * b)
    rings = np.unique(np.round(pattern.d_spacings / ANGSTROM, 6))[::-1]
    d_10, d_11 = rings[0] * ANGSTROM, rings[1] * ANGSTROM
    assert 2 * d_10 / np.sqrt(3) == pytest.approx(material.lattice_constant)
    assert 2 * d_11 == pytest.approx(material.lattice_constant)


def test_graphene_d_spacings_in_angstrom():
    """Graphene, a = 2.46 Å: d_10 = 2.13 Å and d_11 = 1.23 Å."""
    lat = honeycomb_lattice(GRAPHENE.lattice_constant)
    pattern = diffraction_pattern(lat, (6, 6), g_max=1.8 * np.linalg.norm(lat.b1))
    rings = np.unique(np.round(pattern.d_spacings / ANGSTROM, 2))
    assert rings == pytest.approx([1.23, 2.13])


def test_structure_factor_of_the_two_site_basis(lattice):
    """S(G) = f_A + f_B exp(-2i pi (h + k) / 3), since G . tau_B = 2 pi (h + k) / 3.

    h + k multiple of 3: the two sites scatter in phase, |S|^2 = (f_A + f_B)^2.
    Otherwise: |S|^2 = f_A^2 + f_B^2 - f_A f_B.
    """
    f_a, f_b = MOS2.site_atomic_numbers
    for h, k in [(1, 0), (0, 1), (1, 1), (2, 1), (1, 2), (3, 0)]:
        g = (h * lattice.b1 + k * lattice.b2)[np.newaxis, :]
        s2 = abs(structure_factor(g, lattice.basis, (f_a, f_b))[0]) ** 2
        if (h + k) % 3 == 0:
            expected = (f_a + f_b) ** 2
        else:
            expected = f_a**2 + f_b**2 - f_a * f_b
        assert s2 == pytest.approx(expected)


@pytest.mark.parametrize("material", MATERIALS.values(), ids=lambda m: m.name)
def test_diffraction_by_direct_sum_over_a_finite_crystal(material):
    """Independent check of the spots: sum the scattered waves of every atom
    of a 12 x 12 crystal, F(dk) = sum_j f_j exp(-i dk . r_j) (Kittel Eq. (2.18)).
    At dk = G, F / N_cells equals S(G); away from any G, F nearly cancels."""
    lat = honeycomb_lattice(material.lattice_constant)
    n = 12
    cells = np.array([i * lat.a1 + j * lat.a2 for i in range(n) for j in range(n)])
    atoms = np.concatenate([cells + lat.basis[0], cells + lat.basis[1]])
    f = np.repeat(np.array(material.site_atomic_numbers, dtype=float), n * n)
    pattern = diffraction_pattern(lat, material.site_atomic_numbers,
                                  2.01 * np.linalg.norm(lat.b1))
    F = np.exp(-1j * pattern.g_vectors @ atoms.T) @ f / n**2
    S = structure_factor(pattern.g_vectors, lat.basis, material.site_atomic_numbers)
    assert F == pytest.approx(S)
    dk = 0.37 * lat.b1 + 0.21 * lat.b2  # not a reciprocal lattice vector
    assert abs(np.exp(-1j * atoms @ dk) @ f / n**2) < 0.05 * abs(S).max()
