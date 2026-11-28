"""v3 Bands: tight-binding bands of graphene and MoS2, density of states.

Equations and hypotheses: docs/v3-bandes.md.
References: Kittel ch. 7 (Bloch theorem) and ch. 9, pp. 232-235 (tight
binding); Ashcroft-Mermin ch. 10; Castro Neto et al., Rev. Mod. Phys. 81, 109
(2009); Xiao et al., Phys. Rev. Lett. 108, 196802 (2012); Liu et al., Phys.
Rev. B 88, 085433 (2013).

Energies are in joules (SI); eV only for display (core/units.py).
"""

from dataclasses import dataclass

import numpy as np
from scipy import constants

from core.lattice import brillouin_zone, nearest_neighbor_vectors
from core.units import ANGSTROM, ELECTRONVOLT

# ---------------------------------------------------------------------------
# Graphene: pi bands, nearest-neighbour tight binding
# ---------------------------------------------------------------------------

# Hopping energy between nearest-neighbour p_z orbitals, t ≈ 2.8 eV: Castro
# Neto et al. (2009), Sec. II.A, Eq. (5). The A-B matrix element is -t.
GRAPHENE_HOPPING = 2.8 * ELECTRONVOLT

# Measured Fermi velocity: "c* ≈ 1e6 m/s" (Novoselov et al., Nature 438, 197
# (2005), from the cyclotron mass). Reference value of the v3 criterion.
FERMI_VELOCITY_MEASURED = 1.0e6  # m/s


def graphene_hamiltonian(k_points, lattice, hopping=GRAPHENE_HOPPING, sublattice_gap=0.0):
    """2 x 2 Bloch Hamiltonian of the pi bands, shape (n_k, 2, 2), in J.

    Basis: Bloch sums of the p_z orbitals of sites A and B. The A-B element is
    -t f(k), with f(k) = sum_j exp(i k . delta_j) over the three nearest
    neighbours (v1). sublattice_gap Delta puts the on-site energy +Delta/2 on
    A and -Delta/2 on B: Delta = 0 for graphene, where A and B are
    equivalent; Delta > 0 shows what happens when A and B differ.
    """
    k_points = np.atleast_2d(np.asarray(k_points, dtype=float))
    f = np.exp(1j * (k_points @ nearest_neighbor_vectors(lattice).T)).sum(axis=1)
    H = np.zeros((len(k_points), 2, 2), dtype=complex)
    H[:, 0, 0] = sublattice_gap / 2
    H[:, 1, 1] = -sublattice_gap / 2
    H[:, 0, 1] = -hopping * f
    H[:, 1, 0] = -hopping * np.conj(f)
    return H


def graphene_bands(k_points, lattice, hopping=GRAPHENE_HOPPING, sublattice_gap=0.0):
    """Energies of the two pi bands, shape (n_k, 2), in J, ascending.

    Analytic result: E = ±sqrt(Delta^2/4 + t^2 |f(k)|^2) (Castro Neto et al.
    2009, Eq. (6) with t' = 0, for Delta = 0).
    """
    return np.linalg.eigvalsh(graphene_hamiltonian(k_points, lattice, hopping, sublattice_gap))


def fermi_velocity(lattice, hopping=GRAPHENE_HOPPING, direction=(1.0, 0.0), dq_fraction=1e-4):
    """Slope of the upper pi band at K divided by hbar (m/s), Delta = 0.

    Numerical: v = [E(K + q u) - E(K)] / (hbar q), with a small q along the
    unit vector u. The analytic result is 3 t a_CC / (2 hbar) (Castro Neto et
    al. 2009, Eq. (7), where a is the C-C distance a_CC).
    """
    k = brillouin_zone(lattice).k
    u = np.asarray(direction, dtype=float)
    u = u / np.linalg.norm(u)
    q = dq_fraction * np.linalg.norm(k)
    upper = graphene_bands([k, k + q * u], lattice, hopping)[:, 1]
    return (upper[1] - upper[0]) / (constants.hbar * q)


# ---------------------------------------------------------------------------
# MoS2: three-band model of Liu et al. (2013)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ThreeBandModel:
    """Parameters of the three-band model (Liu et al. 2013).

    Basis: d_z2, d_xy, d_x2-y2 orbitals of the metal atom, on the triangular
    lattice of the Mo atoms (one atom per cell; the S orbitals act through
    effective hoppings). e1, e2: on-site energies; t0 ... t22: nearest-
    neighbour hoppings; soc: spin-orbit parameter lambda. Energies in J,
    lattice constant in m.
    """

    lattice_constant: float
    e1: float
    e2: float
    t0: float
    t1: float
    t2: float
    t11: float
    t12: float
    t22: float
    soc: float
    source: str


def _ev(value):
    return value * ELECTRONVOLT


# Liu et al., Phys. Rev. B 88, 085433 (2013): Table II (MoS2, nearest-
# neighbour model fitted to GGA bands) and Table IV (lambda = 0.073 eV).
MOS2_LIU_2013 = ThreeBandModel(
    lattice_constant=3.190 * ANGSTROM,
    e1=_ev(1.046), e2=_ev(2.104),
    t0=_ev(-0.184), t1=_ev(0.401), t2=_ev(0.507),
    t11=_ev(0.218), t12=_ev(0.338), t22=_ev(0.057),
    soc=_ev(0.073),
    source="Liu et al., Phys. Rev. B 88, 085433 (2013), tableaux II et IV",
)

# Orbital angular momentum L_z in the basis (d_z2, d_xy, d_x2-y2), Liu et al.
# Eq. (26) (in units of hbar).
L_Z = np.array([[0, 0, 0], [0, 0, 2j], [0, -2j, 0]])


def mos2_hamiltonian(k_points, model=MOS2_LIU_2013, spin=0):
    """3 x 3 Bloch Hamiltonian, shape (n_k, 3, 3), in J.

    Liu et al. (2013), Eqs. (4)-(11), with (alpha, beta) = (k_x a / 2,
    sqrt(3) k_y a / 2). spin = +1 or -1 adds the spin-orbit term
    spin * (lambda / 2) L_z of Eq. (27): the spin is not mixed, so each spin
    has its own 3 x 3 block. spin = 0: no spin-orbit coupling.
    """
    k = np.atleast_2d(np.asarray(k_points, dtype=float))
    m = model
    al = 0.5 * k[:, 0] * m.lattice_constant
    be = np.sqrt(3) / 2 * k[:, 1] * m.lattice_constant
    ca, sa, cb, sb = np.cos(al), np.sin(al), np.cos(be), np.sin(be)
    c2a, s2a = np.cos(2 * al), np.sin(2 * al)
    h0 = 2 * m.t0 * (c2a + 2 * ca * cb) + m.e1
    h1 = -2 * np.sqrt(3) * m.t2 * sa * sb + 2j * m.t1 * (s2a + sa * cb)
    h2 = 2 * m.t2 * (c2a - ca * cb) + 2j * np.sqrt(3) * m.t1 * ca * sb
    h11 = 2 * m.t11 * c2a + (m.t11 + 3 * m.t22) * ca * cb + m.e2
    h22 = 2 * m.t22 * c2a + (3 * m.t11 + m.t22) * ca * cb + m.e2
    h12 = np.sqrt(3) * (m.t22 - m.t11) * sa * sb + 4j * m.t12 * sa * (ca - cb)
    H = np.empty((len(k), 3, 3), dtype=complex)
    H[:, 0, 0], H[:, 0, 1], H[:, 0, 2] = h0, h1, h2
    H[:, 1, 0], H[:, 1, 1], H[:, 1, 2] = np.conj(h1), h11, h12
    H[:, 2, 0], H[:, 2, 1], H[:, 2, 2] = np.conj(h2), np.conj(h12), h22
    return H + spin * m.soc / 2 * L_Z


def mos2_bands(k_points, model=MOS2_LIU_2013, spin_orbit=True):
    """Energies, shape (n_k, 2, 3), in J: [spin up, spin down] x 3 bands.

    Bands in ascending order. The lowest band is full (two electrons per Mo,
    configuration d2): it is the valence band; the next one is the conduction
    band. Without spin-orbit coupling the two spins have the same energies.
    """
    if not spin_orbit:
        energies = np.linalg.eigvalsh(mos2_hamiltonian(k_points, model, 0))
        return np.stack([energies, energies], axis=1)
    up = np.linalg.eigvalsh(mos2_hamiltonian(k_points, model, +1))
    down = np.linalg.eigvalsh(mos2_hamiltonian(k_points, model, -1))
    return np.stack([up, down], axis=1)


# ---------------------------------------------------------------------------
# Analysis: density of states, effective mass
# ---------------------------------------------------------------------------

def density_of_states(energies, cell_area, bin_edges, spin_degeneracy):
    """Density of states per unit area and energy, 1/(J m^2), by histogram.

    energies: band energies on the uniform grid of core.lattice.uniform_k_grid
        (first axis: the N_k k-points; other axes: bands, spins...).
    Each k-point carries one state per band and per spin, and the N_k
    k-points stand for one cell of area A_c (Kittel p. 180), so
        g(E) = spin_degeneracy * (number of energies in the bin) / (N_k A_c dE).
    spin_degeneracy: 2 if the energies are listed once for both spins, 1 if
    each spin is listed separately. Returns (bin centres, g).
    """
    energies = np.asarray(energies)
    counts, edges = np.histogram(energies.ravel(), bins=bin_edges)
    g = spin_degeneracy * counts / (energies.shape[0] * cell_area * np.diff(edges))
    return 0.5 * (edges[1:] + edges[:-1]), g


def effective_mass(band_energy, k0, direction, dq):
    """m* = hbar^2 / (d^2E/dk^2) along `direction` at k0 (kg), Kittel p. 197.

    band_energy: function of an array of k-points (n, 2) returning the
    energies (n,) of one band, in J. Second derivative by finite differences
    with step dq (1/m). Positive near a band minimum, negative near a maximum.
    """
    u = np.asarray(direction, dtype=float)
    u = u / np.linalg.norm(u)
    k0 = np.asarray(k0, dtype=float)
    e_minus, e_0, e_plus = band_energy(np.array([k0 - dq * u, k0, k0 + dq * u]))
    return constants.hbar**2 * dq**2 / (e_plus + e_minus - 2 * e_0)
