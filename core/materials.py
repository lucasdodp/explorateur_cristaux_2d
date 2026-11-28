"""Crystal structure data of the 2D materials (structure only, with sources).

Both materials share the same geometry seen from above: a hexagonal Bravais
lattice with a two-site basis (honeycomb). Only the lattice constant and the
atoms on the two sites change.

Parameters of the physical models (force constants, hoppings...) do NOT go
here: they stay in the module that uses them (phonons.py, bands.py...).
"""

from dataclasses import dataclass

from scipy.constants import atomic_mass

from core.units import ANGSTROM

# Standard atomic weights (conventional values), IUPAC 2021, times the atomic
# mass unit u = 1.66054e-27 kg. Used by the phonon model (v2).
ATOMIC_MASSES = {
    "C": 12.011 * atomic_mass,
    "Mo": 95.95 * atomic_mass,
    "S": 32.06 * atomic_mass,
}


@dataclass(frozen=True)
class Material:
    """Structure of a honeycomb monolayer, projected onto the plane.

    lattice_constant: |a1| = |a2|, in m.
    site_labels: what sits on sites A and B (for display).
    site_atomic_numbers: total number of electrons on each projected site,
        used as a crude atomic form factor in the diffraction model.
    """

    name: str
    lattice_constant: float
    site_labels: tuple[str, str]
    site_atomic_numbers: tuple[int, int]
    source: str


GRAPHENE = Material(
    name="Graphene",
    # a = sqrt(3) * a_CC with a_CC = 1.42 Å (carbon-carbon distance),
    # Castro Neto et al., Rev. Mod. Phys. 81, 109 (2009), Sec. II.A.
    lattice_constant=2.46 * ANGSTROM,
    site_labels=("C", "C"),
    site_atomic_numbers=(6, 6),  # Z(C) = 6
    source="Castro Neto et al., Rev. Mod. Phys. 81, 109 (2009)",
)

MOS2 = Material(
    name="MoS2",
    # Relaxed lattice constant (GGA), Liu et al., Phys. Rev. B 88, 085433
    # (2013), Table II. Same value as the three-band model used in v3.
    # The experimental value usually quoted is about 3.16 Å (primary source
    # still to be found), i.e. about 1 % smaller.
    lattice_constant=3.190 * ANGSTROM,
    # Site A: one Mo. Site B: two S, one above and one below the Mo plane;
    # seen from above they sit on the same point.
    site_labels=("Mo", "S2"),
    site_atomic_numbers=(42, 2 * 16),  # Z(Mo) = 42, Z(S) = 16
    source="Liu et al., Phys. Rev. B 88, 085433 (2013)",
)

MATERIALS = {m.name: m for m in (GRAPHENE, MOS2)}
