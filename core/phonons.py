"""v2 Phonons: force-constant model of graphene, dynamical matrix, dispersion,
mode animation and lattice heat capacity.

Equations and hypotheses: docs/v2-phonons.md.
References: Kittel ch. 4 and 5; Ashcroft-Mermin ch. 22, Eqs. (22.54)-(22.68);
L. Wirtz and A. Rubio, Solid State Commun. 131, 141 (2004).

Model. Two atoms at a distance r interact through a 3 x 3 spring tensor K. In
the frame of the bond (n along the bond, t in the plane and perpendicular to
the bond, z out of the plane), the tensor is diagonal,
    K = diag(phi_r, phi_ti, phi_to),
with one set of three constants per shell of neighbours (four shells).
Equation of motion of atom i:
    M_i d2u_i/dt2 = sum over neighbours j of K_ij (u_j - u_i).
The plane wave u_i = e_i / sqrt(M_i) exp(i(k . r_i - omega t)) turns it into
the eigenvalue problem omega^2 e = D(k) e, with the dynamical matrix
    D_ii += K_ij / M_i                                (one term per bond)
    D_ij -= K_ij exp(i k . d_ij) / sqrt(M_i M_j)     (d_ij = r_j - r_i).
The first term makes a rigid translation cost no energy (sum rule,
Ashcroft-Mermin Eq. (22.51)), so three frequencies vanish at Gamma.
"""

from dataclasses import dataclass

import numpy as np
from scipy import constants

from core.lattice import honeycomb_lattice, uniform_k_grid
from core.materials import ATOMIC_MASSES, GRAPHENE
from core.units import INVERSE_CM


def _read_only(array):
    """Return a copy of `array` that cannot be modified by mistake."""
    array = np.array(array)
    array.setflags(write=False)
    return array


# ---------------------------------------------------------------------------
# Force constants (with sources)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ForceConstants:
    """Force constants of the neighbour shells 1, 2, 3, 4, in N/m.

    radial: phi_r, stretching of the bond.
    in_plane: phi_ti, displacement in the plane, perpendicular to the bond.
    out_of_plane: phi_to, displacement perpendicular to the plane.
    """

    radial: tuple
    in_plane: tuple
    out_of_plane: tuple
    source: str


def _from_1e4_dyn_per_cm(values):
    """The literature gives force constants in 1e4 dyn/cm; 1 dyn/cm = 1e-3 N/m."""
    return tuple(1e4 * 1e-3 * v for v in values)


# Wirtz and Rubio (2004), Table 3, column "4NNFC diagonal, fit to GGA": the 12
# constants fitted to their ab initio (GGA) phonon dispersion of graphene.
# The paper reports an average deviation of 1 % and a largest deviation of 4 %
# (at K) from the GGA dispersion. Default model of the application.
WIRTZ_RUBIO_2004 = ForceConstants(
    radial=_from_1e4_dyn_per_cm((39.87, 7.29, -2.64, 0.10)),
    in_plane=_from_1e4_dyn_per_cm((17.28, -4.61, 3.31, 0.79)),
    out_of_plane=_from_1e4_dyn_per_cm((9.89, -0.82, 0.58, -0.52)),
    source="Wirtz et Rubio, Solid State Commun. 131, 141 (2004), tableau 3",
)

# Older parametrisation fitted to graphite data: Jishi et al., Chem. Phys.
# Lett. 209, 77 (1993). Same values in Table 3 of Wirtz and Rubio (2004)
# (column "Ref. [5]") and in R. Saito, G. Dresselhaus, M. S. Dresselhaus,
# Physical Properties of Carbon Nanotubes (1998). Kept for comparison.
JISHI_1993 = ForceConstants(
    radial=_from_1e4_dyn_per_cm((36.50, 8.80, 3.00, -1.92)),
    in_plane=_from_1e4_dyn_per_cm((24.50, -3.23, -5.25, 2.29)),
    out_of_plane=_from_1e4_dyn_per_cm((9.82, -0.40, 0.15, -0.58)),
    source="Jishi et al., Chem. Phys. Lett. 209, 77 (1993)",
)

# Measured G peak of graphene (Raman): "the G peak at ~1580 cm-1 [...] is due
# to the doubly degenerate zone centre E2g mode", Ferrari et al., Phys. Rev.
# Lett. 97, 187401 (2006). Reference value of the v2 criterion.
G_PEAK_RAMAN = 1580 * INVERSE_CM  # rad/s

N_SHELLS = 4


# ---------------------------------------------------------------------------
# Neighbours and spring tensors
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Bonds:
    """All pairs (atom of the cell at the origin, neighbour) up to shell 4.

    site, neighbor_site: index (0 = A, 1 = B) of the two atoms, shape (n,).
    vector: d = r_neighbour - r_site, in m, shape (n, 2).
    shell: 1 to 4, shape (n,).
    """

    site: np.ndarray
    neighbor_site: np.ndarray
    vector: np.ndarray
    shell: np.ndarray


def neighbor_shells(lattice, n_shells=N_SHELLS, n_cells=4):
    """Neighbours of each site of the basis, sorted into shells by distance.

    Brute force: every atom of a (2 n_cells + 1)^2 patch, grouped by its
    distance to the site. Graphene: 3, 6, 3 and 6 neighbours at a_CC,
    sqrt(3) a_CC, 2 a_CC and sqrt(7) a_CC (shell 2 on the same sublattice).
    """
    n = np.arange(-n_cells, n_cells + 1)
    n1, n2 = np.meshgrid(n, n, indexing="ij")
    R = np.outer(n1.ravel(), lattice.a1) + np.outer(n2.ravel(), lattice.a2)
    n_sites = len(lattice.basis)
    sites, neighbors, vectors, shells = [], [], [], []
    for i, tau_i in enumerate(lattice.basis):
        d = np.concatenate([R + tau_j - tau_i for tau_j in lattice.basis])
        j = np.repeat(np.arange(n_sites), len(R))
        r = np.linalg.norm(d, axis=1)
        other = r > 1e-6 * lattice.a  # remove the atom itself
        d, j, r = d[other], j[other], r[other]
        radii = np.unique(np.round(r / lattice.a, 9))[:n_shells] * lattice.a
        for shell, radius in enumerate(radii, start=1):
            in_shell = np.isclose(r, radius, rtol=1e-6, atol=0)
            sites.append(np.full(in_shell.sum(), i))
            neighbors.append(j[in_shell])
            vectors.append(d[in_shell])
            shells.append(np.full(in_shell.sum(), shell))
    return Bonds(
        site=_read_only(np.concatenate(sites)),
        neighbor_site=_read_only(np.concatenate(neighbors)),
        vector=_read_only(np.concatenate(vectors)),
        shell=_read_only(np.concatenate(shells)),
    )


def spring_tensors(bonds, force_constants):
    """Spring tensor K of every bond, shape (n, 3, 3), in N/m.

    K = phi_r n n^T + phi_ti t t^T + phi_to z z^T, with n the unit vector
    along the bond, t = z x n its in-plane perpendicular and z the normal to
    the plane: the tensor diag(phi_r, phi_ti, phi_to) of the bond frame,
    rotated by the angle of the bond.
    """
    n = bonds.vector / np.linalg.norm(bonds.vector, axis=1)[:, np.newaxis]
    zeros = np.zeros(len(n))
    n3 = np.column_stack([n[:, 0], n[:, 1], zeros])
    t3 = np.column_stack([-n[:, 1], n[:, 0], zeros])
    z3 = np.array([0.0, 0.0, 1.0])
    shell = bonds.shell - 1
    phi_r = np.asarray(force_constants.radial)[shell]
    phi_ti = np.asarray(force_constants.in_plane)[shell]
    phi_to = np.asarray(force_constants.out_of_plane)[shell]
    return (phi_r[:, None, None] * n3[:, :, None] * n3[:, None, :]
            + phi_ti[:, None, None] * t3[:, :, None] * t3[:, None, :]
            + phi_to[:, None, None] * np.outer(z3, z3))


@dataclass(frozen=True)
class PhononModel:
    """Everything needed to build D(k).

    lattice: core.lattice.Lattice; bonds: Bonds; tensors: spring tensor of
    each bond (N/m), shape (n_bonds, 3, 3); masses: mass of each site (kg).
    """

    lattice: object
    bonds: Bonds
    tensors: np.ndarray
    masses: np.ndarray
    force_constants: ForceConstants


def graphene_phonon_model(force_constants=WIRTZ_RUBIO_2004):
    """Graphene: honeycomb lattice (v1), two carbon atoms, four shells."""
    lattice = honeycomb_lattice(GRAPHENE.lattice_constant)
    bonds = neighbor_shells(lattice)
    return PhononModel(
        lattice=lattice,
        bonds=bonds,
        tensors=_read_only(spring_tensors(bonds, force_constants)),
        masses=_read_only([ATOMIC_MASSES["C"], ATOMIC_MASSES["C"]]),
        force_constants=force_constants,
    )


# ---------------------------------------------------------------------------
# Dynamical matrix and normal modes
# ---------------------------------------------------------------------------

def dynamical_matrix(model, k_points):
    """D(k) for an array of wave vectors, shape (n_k, 3 n_sites, 3 n_sites).

    Unit (rad/s)^2. Row and column index: 3 * site + alpha, alpha = x, y, z.
    """
    k_points = np.atleast_2d(np.asarray(k_points, dtype=float))
    size = 3 * len(model.masses)
    D = np.zeros((len(k_points), size, size), dtype=complex)
    b = model.bonds
    for i, j, d, K in zip(b.site, b.neighbor_site, b.vector, model.tensors):
        si, sj = slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
        phase = np.exp(1j * (k_points @ d))  # shape (n_k,)
        D[:, si, si] += K / model.masses[i]
        D[:, si, sj] -= phase[:, None, None] * K / np.sqrt(model.masses[i] * model.masses[j])
    return D


OUT_OF_PLANE = [2, 5]  # z of A and B
IN_PLANE = [0, 1, 3, 4]  # x, y of A and B
BRANCH_NAMES = ("ZA", "ZO", "in-plane 1", "in-plane 2", "in-plane 3", "in-plane 4")


@dataclass(frozen=True)
class NormalModes:
    """Normal modes of a planar crystal at an array of wave vectors.

    frequencies: omega (rad/s), shape (n_k, 6). Columns 0-1: out-of-plane
        modes ZA and ZO; columns 2-5: in-plane modes by increasing frequency.
        A negative value means omega^2 < 0 (unstable mode, from the model),
        stored as -sqrt(|omega^2|).
    vectors: mass-weighted polarisation vectors, shape (n_k, 6, 6);
        vectors[:, :, s] goes with frequencies[:, s] (component 3 site + alpha).
    """

    frequencies: np.ndarray
    vectors: np.ndarray


def normal_modes(model, k_points):
    """Diagonalise D(k), separately for the out-of-plane and in-plane blocks.

    In a flat crystal symmetric under z -> -z, an in-plane displacement creates
    no out-of-plane force (and conversely): D has no element coupling the two
    blocks. Diagonalising them apart keeps the ZA and ZO branches identified.
    """
    D = dynamical_matrix(model, k_points)
    coupling = D[:, IN_PLANE, :][:, :, OUT_OF_PLANE]
    if not np.allclose(coupling, 0):
        raise ValueError("in-plane and out-of-plane motions are coupled")
    w2_z, v_z = np.linalg.eigh(D[:, OUT_OF_PLANE, :][:, :, OUT_OF_PLANE])
    w2_p, v_p = np.linalg.eigh(D[:, IN_PLANE, :][:, :, IN_PLANE])
    w2 = np.concatenate([w2_z, w2_p], axis=1)
    vectors = np.zeros((len(D), 6, 6), dtype=complex)
    vectors[:, OUT_OF_PLANE, 0:2] = v_z
    vectors[:, IN_PLANE, 2:6] = v_p
    omega = np.sign(w2) * np.sqrt(np.abs(w2))
    return NormalModes(frequencies=_read_only(omega), vectors=_read_only(vectors))


# ---------------------------------------------------------------------------
# Animation of one mode (core computes u(t); the panel only advances t)
# ---------------------------------------------------------------------------

def mode_amplitudes(model, k, branch):
    """Complex displacement amplitude of each site for one mode, and omega.

    The eigenvectors are mass-weighted (Ashcroft-Mermin Eq. (22.68)): the
    displacement is e / sqrt(M). Amplitudes are scaled so that the largest
    one has length 1 (the harmonic model does not fix the amplitude).
    Returns (amplitudes of shape (n_sites, 3), omega in rad/s).
    """
    modes = normal_modes(model, [k])
    e = modes.vectors[0, :, branch].reshape(-1, 3)
    u = e / np.sqrt(model.masses)[:, np.newaxis]
    u = u / np.linalg.norm(u, axis=1).max()
    return u, modes.frequencies[0, branch]


def displacements(positions, sublattice, k, amplitudes, omega, t):
    """Real displacement of every atom at time t, shape (n_atoms, 3).

    u_j(t) = Re[A_s exp(i (k . r_j - omega t))], with s the sublattice of
    atom j (Ashcroft-Mermin Eq. (22.67)). positions in m, shape (n_atoms, 2).
    """
    phase = np.exp(1j * (positions @ np.asarray(k) - omega * t))
    return np.real(np.asarray(amplitudes)[sublattice] * phase[:, np.newaxis])


# ---------------------------------------------------------------------------
# Lattice heat capacity (Kittel ch. 5)
# ---------------------------------------------------------------------------

def frequency_grid(model, n_grid=48):
    """Frequencies on the uniform grid of core.lattice.uniform_k_grid.

    The grid does not contain Gamma (three zero frequencies). Shape
    (n_grid**2, 6), in rad/s.
    """
    return normal_modes(model, uniform_k_grid(model.lattice, n_grid)).frequencies


def heat_capacity(frequencies, temperature):
    """Lattice heat capacity at constant volume, per atom (J/K).

    Kittel Eq. (5.10): C = k_B sum over modes of x^2 e^x / (e^x - 1)^2, with
    x = hbar omega / k_B T, divided by the number of atoms. Each mode gives at
    most k_B (limit x -> 0), so C -> 3 k_B per atom at high temperature
    (Dulong and Petit).
    frequencies: shape (n_k, 3 n_sites) from frequency_grid. Unstable modes
    (negative values), if any, are counted with |omega|.
    temperature: in K, scalar or array.
    """
    T = np.atleast_1d(np.asarray(temperature, dtype=float))
    w = np.abs(np.asarray(frequencies)).ravel()
    x = constants.hbar * w[np.newaxis, :] / (constants.k * T[:, np.newaxis])
    # x^2 e^x / (e^x - 1)^2 = x^2 e^-x / (1 - e^-x)^2, written to avoid overflow
    small = x < 1e-6
    x_safe = np.where(small, 1.0, x)
    einstein = np.where(small, 1.0, x_safe**2 * np.exp(-x_safe) / np.expm1(-x_safe) ** 2)
    n_atoms = frequencies.shape[0] * frequencies.shape[1] / 3
    C = constants.k * einstein.sum(axis=1) / n_atoms
    return C if np.ndim(temperature) else C[0]
