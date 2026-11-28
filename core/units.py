"""Unit conversions for display only.

All calculations in `core/` use SI units. Convert only when showing a value:
    length_in_angstrom = length_in_m / ANGSTROM
    k_in_inverse_angstrom = k_in_inverse_m * ANGSTROM
    energy_in_ev = energy_in_joule / ELECTRONVOLT
    wavenumber_in_cm = angular_frequency_in_rad_per_s / INVERSE_CM
    molar_heat_capacity = heat_capacity_per_atom * AVOGADRO
"""

from math import pi

from scipy import constants

ANGSTROM = 1e-10  # m

ELECTRONVOLT = constants.e  # J

# Spectroscopists give vibration frequencies as a wavenumber 1/lambda in cm^-1:
# f = c * wavenumber, omega = 2 pi f. One cm^-1 corresponds to this angular
# frequency (c in cm/s):
INVERSE_CM = 2 * pi * constants.c * 100  # rad/s

AVOGADRO = constants.N_A  # 1/mol
