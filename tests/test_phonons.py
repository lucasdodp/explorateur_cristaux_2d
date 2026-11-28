"""Tests of core/phonons.py (v2 Phonons).

Validation criterion of v2: optical frequency of graphene at the zone centre
within 10 % of the Raman value (G peak, ~1580 cm-1), and Dulong-Petit limit of
the heat capacity. The other tests check the model step by step.
"""

import numpy as np
import pytest
from scipy import constants

from core.lattice import brillouin_zone
from core.phonons import (
    G_PEAK_RAMAN,
    JISHI_1993,
    WIRTZ_RUBIO_2004,
    displacements,
    dynamical_matrix,
    frequency_grid,
    graphene_phonon_model,
    heat_capacity,
    mode_amplitudes,
    normal_modes,
    spring_tensors,
    Bonds,
)
from core.units import INVERSE_CM

MODELS = {"Wirtz-Rubio 2004": WIRTZ_RUBIO_2004, "Jishi 1993": JISHI_1993}


@pytest.fixture(scope="module")
def model():
    return graphene_phonon_model(WIRTZ_RUBIO_2004)


@pytest.fixture(scope="module")
def bz(model):
    return brillouin_zone(model.lattice)


def frequencies_cm(model, k):
    """Frequencies (cm-1) at one wave vector, in the order of normal_modes."""
    return normal_modes(model, [k]).frequencies[0] / INVERSE_CM


# --- Neighbours and springs -------------------------------------------------

def test_four_neighbour_shells_of_graphene(model):
    """3, 6, 3, 6 neighbours at a_CC, sqrt(3) a_CC, 2 a_CC, sqrt(7) a_CC;
    shell 2 on the same sublattice, shells 1, 3, 4 on the other one."""
    a_cc = model.lattice.a / np.sqrt(3)
    b = model.bonds
    for site in (0, 1):
        mine = b.site == site
        counts = np.bincount(b.shell[mine], minlength=5)[1:]
        assert counts.tolist() == [3, 6, 3, 6]
        for shell, factor in zip((1, 2, 3, 4), (1, np.sqrt(3), 2, np.sqrt(7))):
            sel = mine & (b.shell == shell)
            assert np.linalg.norm(b.vector[sel], axis=1) == pytest.approx(
                np.full(sel.sum(), factor * a_cc))
            same_sublattice = b.neighbor_site[sel] == site
            assert same_sublattice.all() if shell == 2 else not same_sublattice.any()


def test_spring_tensor_is_diagonal_in_the_bond_frame():
    """Bond along x: K = diag(phi_r, phi_ti, phi_to). Bond at 120 degrees: same
    eigenvalues, with the radial one along the bond."""
    angle = np.deg2rad(120)
    bonds = Bonds(site=np.array([0, 0]), neighbor_site=np.array([1, 1]),
                  vector=np.array([[1.0, 0.0], [np.cos(angle), np.sin(angle)]]),
                  shell=np.array([1, 1]))
    K = spring_tensors(bonds, WIRTZ_RUBIO_2004)
    phi = (WIRTZ_RUBIO_2004.radial[0], WIRTZ_RUBIO_2004.in_plane[0],
           WIRTZ_RUBIO_2004.out_of_plane[0])
    assert K[0] == pytest.approx(np.diag(phi))
    assert np.sort(np.linalg.eigvalsh(K[1])) == pytest.approx(np.sort(phi))
    n = np.array([np.cos(angle), np.sin(angle), 0.0])
    assert K[1] @ n == pytest.approx(phi[0] * n)


# --- Dynamical matrix -------------------------------------------------------

def test_dynamical_matrix_is_hermitian(model):
    rng = np.random.default_rng(1)
    k = rng.normal(size=(5, 2)) * np.linalg.norm(model.lattice.b1)
    D = dynamical_matrix(model, k)
    assert D == pytest.approx(np.conj(np.transpose(D, (0, 2, 1))))


def test_sum_rule_three_zero_frequencies_at_gamma(model, bz):
    """A rigid translation costs no energy (Ashcroft-Mermin Eq. (22.51))."""
    w = np.sort(np.abs(frequencies_cm(model, bz.gamma)))
    assert w[:3] == pytest.approx([0, 0, 0], abs=1e-3)
    assert w[3] > 500


def test_in_plane_and_out_of_plane_motions_decouple(model):
    """Flat crystal: no force out of the plane for an in-plane displacement."""
    k = np.array([0.3, 0.7]) * np.linalg.norm(model.lattice.b1)
    D = dynamical_matrix(model, [k])[0]
    assert D[np.ix_([0, 1, 3, 4], [2, 5])] == pytest.approx(np.zeros((4, 2)), abs=1e-12)


def test_symmetries_of_the_dispersion(model):
    """omega(k) = omega(-k) (time reversal) = omega(R60 k) (hexagonal symmetry)."""
    k = np.array([0.31, 0.12]) * np.linalg.norm(model.lattice.b1)
    c, s = np.cos(np.pi / 3), np.sin(np.pi / 3)
    rotated = np.array([[c, -s], [s, c]]) @ k
    w = np.sort(frequencies_cm(model, k))
    assert np.sort(frequencies_cm(model, -k)) == pytest.approx(w)
    assert np.sort(frequencies_cm(model, rotated)) == pytest.approx(w)


@pytest.mark.parametrize("fc", MODELS.values(), ids=MODELS.keys())
def test_frequencies_at_gamma_and_k_match_the_analytic_formulas(fc):
    """docs/v2-phonons.md, section 3. At Gamma, only the shells on the other
    sublattice (1, 3, 4: 3, 3 and 6 bonds) stretch in the optical modes:
        w_G^2  = [3(r1 + ti1) + 3(r3 + ti3) + 6(r4 + ti4)] / M
        w_ZO^2 = 2 [3 to1 + 3 to3 + 6 to4] / M.
    At K the out-of-plane A-B couplings cancel, ZA and ZO are degenerate:
        w^2 = [3 to1 + 9 to2 + 3 to3 + 6 to4] / M.
    """
    m = graphene_phonon_model(fc)
    bz = brillouin_zone(m.lattice)
    M = m.masses[0]
    r, ti, to = (np.array(x) for x in (fc.radial, fc.in_plane, fc.out_of_plane))
    w_g = np.sqrt((3 * (r[0] + ti[0]) + 3 * (r[2] + ti[2]) + 6 * (r[3] + ti[3])) / M)
    w_zo = np.sqrt(2 * (3 * to[0] + 3 * to[2] + 6 * to[3]) / M)
    w_k = np.sqrt((3 * to[0] + 9 * to[1] + 3 * to[2] + 6 * to[3]) / M)
    at_gamma = frequencies_cm(m, bz.gamma)
    at_k = frequencies_cm(m, bz.k)
    assert at_gamma[4:] == pytest.approx([w_g / INVERSE_CM] * 2, rel=1e-9)
    assert at_gamma[1] == pytest.approx(w_zo / INVERSE_CM, rel=1e-9)
    assert at_k[:2] == pytest.approx([w_k / INVERSE_CM] * 2, rel=1e-9)


# --- Validation criterion and comparison with published values --------------

@pytest.mark.parametrize("fc", MODELS.values(), ids=MODELS.keys())
def test_v2_criterion_g_mode_within_10_percent_of_raman(fc):
    """v2 criterion: in-plane optical frequency at Gamma within 10 % of the
    G peak, ~1580 cm-1 (Ferrari et al., PRL 97, 187401 (2006))."""
    m = graphene_phonon_model(fc)
    w_g = frequencies_cm(m, brillouin_zone(m.lattice).gamma)[5]
    assert w_g == pytest.approx(G_PEAK_RAMAN / INVERSE_CM, rel=0.10)
    # In fact both parametrisations are within 1 %.
    assert w_g == pytest.approx(1580, rel=0.01)


def test_agreement_with_the_ab_initio_dispersion(model, bz):
    """Wirtz and Rubio (2004), Table 1, GGA column of the authors ("this work",
    the calculation the force constants were fitted to): Gamma ZO 884, Gamma
    LO/TO 1569, M LA 1338, LO 1346, TO 1396 cm-1. At K, the printed DFT values
    span 535-539 (ZA/ZO), 994-1004 (TA), 1220-1246 (LO/LA), 1289-1371 (TO).
    The paper notes that four shells cannot give a very accurate fit; we
    require 5 %.
    """
    gamma = frequencies_cm(model, bz.gamma)
    assert gamma[1] == pytest.approx(884, rel=0.05)
    assert gamma[5] == pytest.approx(1569, rel=0.05)
    m_point = frequencies_cm(model, bz.m)
    assert m_point[3:] == pytest.approx([1338, 1346, 1396], rel=0.05)
    k_point = frequencies_cm(model, bz.k)
    for value, (low, high) in zip([k_point[0], k_point[2], k_point[3], k_point[5]],
                                  [(535, 539), (994, 1004), (1220, 1246), (1289, 1371)]):
        assert 0.95 * low <= value <= 1.05 * high


def test_no_unstable_mode_with_the_default_force_constants(model):
    assert (frequency_grid(model, 24) >= 0).all()


def test_older_parametrisation_has_a_slightly_unstable_za_branch_near_gamma():
    """Known limitation: with the Jishi (1993) constants, sum_n N_n phi_to^(n)
    r_n^2 < 0, so omega_ZA^2 < 0 for small k. This is why the application uses
    the Wirtz-Rubio fit by default."""
    m = graphene_phonon_model(JISHI_1993)
    k = np.array([1e8, 0.0])  # 1/m, very close to Gamma
    assert frequencies_cm(m, k)[0] < 0


# --- Heat capacity ----------------------------------------------------------

@pytest.fixture(scope="module")
def grid(model):
    return frequency_grid(model, 32)


def test_dulong_petit_limit(grid):
    """v2 criterion: at high temperature, C -> 3 k_B per atom (Kittel p. 117)."""
    assert heat_capacity(grid, 1e5) == pytest.approx(3 * constants.k, rel=1e-3)
    assert heat_capacity(grid, 1e5) * constants.N_A == pytest.approx(24.94, rel=1e-3)


def test_heat_capacity_vanishes_at_low_temperature_and_increases(grid):
    temperatures = np.array([5, 50, 100, 300, 1000, 3000])
    C = heat_capacity(grid, temperatures)
    assert C[0] < 0.01 * 3 * constants.k
    assert np.all(np.diff(C) > 0)


def test_carbon_is_far_below_dulong_petit_at_room_temperature(grid):
    """Stiff bonds, light atoms: many modes are frozen at 300 K (Kittel p. 117,
    diamond). The model gives about a third of 3 k_B."""
    ratio = heat_capacity(grid, 300) / (3 * constants.k)
    assert 0.25 < ratio < 0.45


# --- Animation of a mode ----------------------------------------------------

def test_g_mode_atoms_move_in_opposition(model, bz):
    """In-plane optical mode at Gamma: A and B move with equal amplitudes in
    opposite directions, the centre of mass stays fixed (Kittel Eq. (4.26))."""
    amplitudes, omega = mode_amplitudes(model, bz.gamma, 5)
    assert amplitudes[0] == pytest.approx(-amplitudes[1])
    assert np.linalg.norm(amplitudes[0]) == pytest.approx(1)
    assert amplitudes[:, 2] == pytest.approx([0, 0])  # in the plane
    assert omega / INVERSE_CM == pytest.approx(1589.5, abs=0.5)


def test_acoustic_mode_atoms_move_together_at_long_wavelength(model):
    k = np.array([1e7, 0.0])  # 1/m, small: wavelength 0.6 um
    amplitudes, _ = mode_amplitudes(model, k, 3)
    assert amplitudes[0] == pytest.approx(amplitudes[1], abs=1e-3)


def test_displacements_are_periodic_in_time(model, bz):
    amplitudes, omega = mode_amplitudes(model, bz.m, 2)
    positions = np.array([[0.0, 0.0], [1e-10, 2e-10], [3e-10, -1e-10]])
    sublattice = np.array([0, 1, 0])
    u0 = displacements(positions, sublattice, bz.m, amplitudes, omega, 0.0)
    period = 2 * np.pi / omega
    u1 = displacements(positions, sublattice, bz.m, amplitudes, omega, period)
    assert u0.shape == (3, 3)
    assert u1 == pytest.approx(u0, abs=1e-12)
    assert np.isrealobj(u0)
