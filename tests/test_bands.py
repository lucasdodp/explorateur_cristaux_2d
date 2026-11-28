"""Tests of core/bands.py (v3 Bands).

Validation criterion of v3: Fermi velocity of graphene ≈ 1e6 m/s (within 10 %);
direct gap of MoS2 at K conforming to the published parameters (Liu et al. 2013).
"""

import numpy as np
import pytest
from scipy import constants

from core.bands import (
    FERMI_VELOCITY_MEASURED,
    GRAPHENE_HOPPING,
    MOS2_LIU_2013,
    density_of_states,
    effective_mass,
    fermi_velocity,
    graphene_bands,
    graphene_hamiltonian,
    mos2_bands,
    mos2_hamiltonian,
)
from core.lattice import brillouin_zone, cell_area, honeycomb_lattice, k_path, uniform_k_grid
from core.materials import GRAPHENE, MOS2
from core.units import ELECTRONVOLT

EV = ELECTRONVOLT
T = GRAPHENE_HOPPING
HBAR = constants.hbar


@pytest.fixture(scope="module")
def graphene():
    return honeycomb_lattice(GRAPHENE.lattice_constant)


@pytest.fixture(scope="module")
def mos2():
    return honeycomb_lattice(MOS2.lattice_constant)


# --- Graphene ---------------------------------------------------------------

def test_graphene_hamiltonian_is_hermitian(graphene):
    k = np.random.default_rng(2).normal(size=(6, 2)) * np.linalg.norm(graphene.b1)
    H = graphene_hamiltonian(k, graphene, T, sublattice_gap=0.5 * EV)
    assert H == pytest.approx(np.conj(np.transpose(H, (0, 2, 1))))


def test_graphene_energies_at_high_symmetry_points(graphene):
    """|f| = 3 at Gamma, 1 at M, 0 at K and K' (docs/v3-bandes.md, section 3.2)."""
    bz = brillouin_zone(graphene)
    e = graphene_bands([bz.gamma, bz.m, bz.k, bz.k_prime], graphene) / T
    assert e[0] == pytest.approx([-3, 3])
    assert e[1] == pytest.approx([-1, 1])
    assert e[2] == pytest.approx([0, 0], abs=1e-12)
    assert e[3] == pytest.approx([0, 0], abs=1e-12)


def test_graphene_bands_match_the_closed_formula(graphene):
    """E = ±t sqrt(3 + 2[cos k.a1 + cos k.a2 + cos k.(a1 - a2)]), Castro Neto
    et al. (2009), Eqs. (5)-(6) with t' = 0."""
    k = np.random.default_rng(3).normal(size=(20, 2)) * np.linalg.norm(graphene.b1)
    a1, a2 = graphene.a1, graphene.a2
    f2 = 3 + 2 * (np.cos(k @ a1) + np.cos(k @ a2) + np.cos(k @ (a1 - a2)))
    expected = np.column_stack([-T * np.sqrt(f2), T * np.sqrt(f2)])
    assert graphene_bands(k, graphene) == pytest.approx(expected)


def test_fermi_velocity_equals_3_t_acc_over_2_hbar_in_every_direction(graphene):
    a_cc = graphene.a / np.sqrt(3)
    analytic = 3 * T * a_cc / (2 * HBAR)
    for angle in (0, 37, 90, 151):
        direction = (np.cos(np.radians(angle)), np.sin(np.radians(angle)))
        assert fermi_velocity(graphene, T, direction) == pytest.approx(analytic, rel=1e-3)


def test_v3_criterion_fermi_velocity_of_graphene(graphene):
    """v3 criterion: v_F ≈ 1e6 m/s within 10 % (measured: Novoselov et al. 2005).

    With t = 2.8 eV (Castro Neto et al. 2009), v_F = 9.06e5 m/s, 9.4 % below
    the measured value: the criterion is met, but with a small margin.
    """
    v_f = fermi_velocity(graphene)
    assert v_f == pytest.approx(FERMI_VELOCITY_MEASURED, rel=0.10)
    assert v_f == pytest.approx(9.06e5, rel=1e-3)


def test_sublattice_gap_opens_a_gap_delta_at_k(graphene):
    """A != B: E = ±sqrt(Delta^2/4 + t^2 |f|^2); gap Delta at K and effective
    mass m* = Delta / (2 v^2), v = 3 t a_CC / (2 hbar) (docs, section 4)."""
    bz = brillouin_zone(graphene)
    delta = 1.0 * EV
    e_k = graphene_bands([bz.k], graphene, T, delta)[0]
    assert e_k[1] - e_k[0] == pytest.approx(delta)
    v = 3 * T * (graphene.a / np.sqrt(3)) / (2 * HBAR)
    upper = lambda k: graphene_bands(k, graphene, T, delta)[:, 1]  # noqa: E731
    dq = 1e-4 * np.linalg.norm(bz.k)
    mass = effective_mass(upper, bz.k, (1.0, 0.0), dq)
    assert mass == pytest.approx(delta / (2 * v**2), rel=1e-3)


@pytest.fixture(scope="module")
def graphene_grid(graphene):
    k = uniform_k_grid(graphene, 600)
    return graphene_bands(k, graphene)


def test_graphene_density_of_states_counts_two_states_per_band_and_cell(graphene, graphene_grid):
    edges = np.linspace(-3.1 * T, 3.1 * T, 400)
    centres, g = density_of_states(graphene_grid, cell_area(graphene), edges, spin_degeneracy=2)
    total = (g * np.diff(edges)).sum() * cell_area(graphene)
    assert total == pytest.approx(4)  # 2 bands x 2 spins per cell


def test_graphene_number_of_states_near_the_dirac_point(graphene, graphene_grid):
    """Integrated DOS of the cones: N(E) = E^2 / (pi hbar^2 v_F^2) per unit
    area between 0 and E (4 = 2 spins x 2 valleys; docs, section 3.5)."""
    e_max = 0.3 * EV
    upper = graphene_grid[:, 1]
    n_numeric = 2 * np.count_nonzero(upper < e_max) / (len(upper) * cell_area(graphene))
    v_f = fermi_velocity(graphene)
    n_cone = e_max**2 / (np.pi * HBAR**2 * v_f**2)
    assert n_numeric == pytest.approx(n_cone, rel=0.05)


# --- MoS2 (Liu et al. 2013) -------------------------------------------------

def test_mos2_model_uses_the_lattice_constant_of_v1():
    assert MOS2_LIU_2013.lattice_constant == pytest.approx(MOS2.lattice_constant)


@pytest.mark.parametrize("spin", [0, +1, -1])
def test_mos2_hamiltonian_is_hermitian(mos2, spin):
    k = np.random.default_rng(4).normal(size=(6, 2)) * np.linalg.norm(mos2.b1)
    H = mos2_hamiltonian(k, spin=spin)
    assert H == pytest.approx(np.conj(np.transpose(H, (0, 2, 1))))


def test_mos2_energies_match_table_1_of_liu(mos2):
    """Liu et al. (2013), Table I: band energies at Gamma, K and M."""
    p = MOS2_LIU_2013
    bz = brillouin_zone(mos2)
    s3 = np.sqrt(3)
    f1 = 0.5 * (p.e1 + p.e2) - p.t0 - 1.5 * p.t11 + 0.5 * p.t22
    f2 = 0.5 * np.sqrt((p.e1 - p.e2 - 2 * p.t0 + 3 * p.t11 - p.t22) ** 2 + 64 * p.t2**2)
    expected = {
        "Gamma": [p.e1 + 6 * p.t0, p.e2 + 3 * (p.t11 + p.t22), p.e2 + 3 * (p.t11 + p.t22)],
        "K": [p.e2 - 1.5 * (p.t11 + p.t22) - 3 * s3 * p.t12, p.e1 - 3 * p.t0,
              p.e2 - 1.5 * (p.t11 + p.t22) + 3 * s3 * p.t12],
        "M": [f1 - f2, p.e2 + p.t11 - 3 * p.t22, f1 + f2],
    }
    points = {"Gamma": bz.gamma, "K": bz.k, "M": bz.m}
    for name, k in points.items():
        energies = mos2_bands([k], spin_orbit=False)[0, 0]
        assert energies == pytest.approx(np.sort(expected[name]), abs=1e-6 * EV)


def test_v3_criterion_gap_of_mos2_at_k_conforms_to_published_parameters(mos2):
    """v3 criterion. Gap at K without spin-orbit coupling: Liu et al. Table I,
    (e1 - 3 t0) - [e2 - 3/2 (t11 + t22) - 3 sqrt(3) t12] = 1.663 eV; the same
    value as the gap Delta = 1.66 eV of Xiao et al. (2012), Table I."""
    k = brillouin_zone(mos2).k
    e = mos2_bands([k], spin_orbit=False)[0, 0]
    assert (e[1] - e[0]) / EV == pytest.approx(1.663, abs=5e-4)
    assert (e[1] - e[0]) / EV == pytest.approx(1.66, rel=0.005)


def _valence_and_conduction_on_path(mos2, spin_orbit):
    bz = brillouin_zone(mos2)
    path = k_path([bz.gamma, bz.k, bz.m, bz.gamma], ("Γ", "K", "M", "Γ"), 300)
    bands = mos2_bands(path.k_points, spin_orbit=spin_orbit)
    valence = bands[:, :, 0].max(axis=1)  # top of the valence band, both spins
    conduction = bands[:, :, 1].min(axis=1)
    return path, valence, conduction


def test_without_spin_orbit_the_valence_maximum_is_at_gamma(mos2):
    """Known limitation of the NN model (docs/v3-bandes.md, section 5.4):
    E_v(Gamma) = e1 + 6 t0 = -0.058 eV is 6.8 meV above E_v(K) = -0.065 eV.
    Liu et al. report a similar 4 meV in their GGA bands."""
    path, valence, _ = _valence_and_conduction_on_path(mos2, spin_orbit=False)
    assert np.argmax(valence) == 0  # Gamma
    gamma_minus_k = valence[0] - valence[300]
    assert gamma_minus_k / EV == pytest.approx(0.0068, abs=2e-4)


def test_with_spin_orbit_the_gap_is_direct_at_k(mos2):
    """v3 criterion (direct gap at K): with lambda = 0.073 eV the top of the
    valence band moves up by lambda at K; both band edges are then at K.
    Gap = 1.663 - 0.073 = 1.590 eV."""
    path, valence, conduction = _valence_and_conduction_on_path(mos2, spin_orbit=True)
    k_index = 300  # K on the path Gamma-K-M-Gamma
    assert np.argmax(valence) == k_index
    assert np.argmin(conduction) == k_index
    gap = conduction[k_index] - valence[k_index]
    assert gap / EV == pytest.approx(1.663 - 0.073, abs=5e-4)


def test_spin_orbit_splitting_at_k(mos2):
    """Valence band split by 2 lambda = 0.146 eV (Liu et al.: 0.148 eV, Table
    IV), conduction band not split (first order); opposite order at K' (spin-
    valley coupling, Xiao et al. 2012)."""
    bz = brillouin_zone(mos2)
    at_k, at_k_prime = mos2_bands([bz.k, bz.k_prime], spin_orbit=True)
    up, down = at_k[0], at_k[1]
    splitting = up[0] - down[0]
    assert splitting == pytest.approx(2 * MOS2_LIU_2013.soc)
    assert splitting / EV == pytest.approx(0.148, rel=0.02)
    assert up[1] == pytest.approx(down[1])
    assert at_k_prime[1][0] - at_k_prime[0][0] == pytest.approx(splitting)


def test_mos2_density_of_states_counts_six_states_per_cell(mos2):
    k = uniform_k_grid(mos2, 200)
    bands = mos2_bands(k, spin_orbit=True)  # spins listed separately
    edges = np.linspace(-1.5 * EV, 4.5 * EV, 300)
    _, g = density_of_states(bands, cell_area(mos2), edges, spin_degeneracy=1)
    assert (g * np.diff(edges)).sum() * cell_area(mos2) == pytest.approx(6)


def test_mos2_effective_masses_at_k_are_isotropic(mos2):
    """C3 symmetry at K: the mass is the same in every direction. Conduction
    band: positive mass (minimum); valence band: negative (maximum)."""
    k = brillouin_zone(mos2).k
    dq = 1e-3 * np.linalg.norm(k)
    masses = {}
    for band, name in ((1, "c"), (0, "v")):
        energy = lambda kk, b=band: mos2_bands(kk, spin_orbit=False)[:, 0, b]  # noqa: E731
        masses[name] = [effective_mass(energy, k, d, dq) for d in ((1, 0), (0, 1))]
    assert masses["c"][0] == pytest.approx(masses["c"][1], rel=1e-2)
    assert masses["v"][0] == pytest.approx(masses["v"][1], rel=1e-2)
    assert masses["c"][0] > 0 > masses["v"][0]
