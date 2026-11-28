"""v2 panel: phonon dispersion of graphene, animation of a mode, heat capacity.

No physics here: frequencies, displacements and heat capacity come from
core.phonons; this file only draws them and advances time (QTimer).
"""

import time

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtWidgets
from scipy import constants

from core.lattice import atom_positions, bond_segments, brillouin_zone, k_path
from core.phonons import (
    BRANCH_NAMES,
    G_PEAK_RAMAN,
    displacements,
    frequency_grid,
    graphene_phonon_model,
    heat_capacity,
    mode_amplitudes,
    normal_modes,
)
from core.units import ANGSTROM, AVOGADRO, ELECTRONVOLT, INVERSE_CM

BRANCH_LABELS = ("ZA (hors du plan)", "ZO (hors du plan)", "dans le plan n° 1",
                 "dans le plan n° 2", "dans le plan n° 3", "dans le plan n° 4")
BRANCH_COLORS = ("#1f77b4", "#1f77b4", "#d62728", "#d62728", "#d62728", "#d62728")
ANIMATION_PERIOD = 2.0  # s on screen for one period of the mode (slowed down)
N_CELLS = 3
TEMPERATURES = np.linspace(5, 3000, 300)  # K


class PhononPanel(QtWidgets.QWidget):
    def __init__(self, state):
        super().__init__()
        self.model = graphene_phonon_model()
        bz = brillouin_zone(self.model.lattice)
        self.path = k_path([bz.gamma, bz.m, bz.k, bz.gamma], ("Γ", "M", "K", "Γ"), 120)
        self.path_modes = normal_modes(self.model, self.path.k_points)
        self.positions, self.sublattice = atom_positions(self.model.lattice, N_CELLS)
        self.grid = frequency_grid(self.model, 48)

        self.dispersion_plot = pg.PlotWidget(title="Dispersion des phonons du graphène")
        self.animation_plot = pg.PlotWidget(title="Mode animé (vue de dessus)")
        self.heat_plot = pg.PlotWidget(title="Chaleur spécifique du réseau")
        self.message = QtWidgets.QLabel()
        self.message.setWordWrap(True)
        self.info = QtWidgets.QLabel()
        self.info.setWordWrap(True)

        self.k_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.k_slider.setRange(0, len(self.path.k_points) - 1)
        self.k_slider.setValue(len(self.path.k_points) - 1)  # back at Gamma
        self.branch_box = QtWidgets.QComboBox()
        self.branch_box.addItems(BRANCH_LABELS)
        self.branch_box.setCurrentIndex(5)  # G mode at Gamma
        self.amplitude_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.amplitude_slider.setRange(0, 40)
        self.amplitude_slider.setValue(20)

        controls = QtWidgets.QFormLayout()
        controls.addRow("Vecteur d'onde (le long de Γ–M–K–Γ)", self.k_slider)
        controls.addRow("Branche", self.branch_box)
        controls.addRow("Amplitude affichée (exagérée)", self.amplitude_slider)
        plots = QtWidgets.QHBoxLayout()
        for plot in (self.dispersion_plot, self.animation_plot, self.heat_plot):
            plots.addWidget(plot)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.message)
        layout.addLayout(plots, stretch=1)
        layout.addLayout(controls)
        layout.addWidget(self.info)

        self._draw_dispersion()
        self._draw_heat_capacity()
        self._setup_animation()
        self.k_slider.valueChanged.connect(self._select_mode)
        self.branch_box.currentIndexChanged.connect(self._select_mode)
        self._select_mode()

        self.start = time.perf_counter()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._animate)
        self.timer.start(30)
        state.material_changed.connect(self.update_material)
        self.update_material(state.material)

    # --- material -----------------------------------------------------------

    def update_material(self, material):
        is_graphene = material.name == "Graphene"
        for widget in (self.dispersion_plot, self.animation_plot, self.heat_plot,
                       self.k_slider, self.branch_box, self.amplitude_slider):
            widget.setEnabled(is_graphene)
        if is_graphene:
            self.message.setText(
                "<b>Graphène</b> — modèle de constantes de force jusqu'aux 4<sup>es</sup> voisins, "
                f"paramètres : {self.model.force_constants.source}.")
        else:
            self.message.setText(
                f"<b>{material.name}</b> — le modèle de phonons de ce matériau n'est pas encore "
                "implémenté (le critère de la v2 porte sur le graphène). Les courbes ci-dessous "
                "sont celles du graphène.")

    # --- dispersion and heat capacity (static) ------------------------------

    def _draw_dispersion(self):
        p = self.dispersion_plot
        x = self.path.distance * ANGSTROM
        w = self.path_modes.frequencies / INVERSE_CM
        for branch in range(6):
            style = QtCore.Qt.PenStyle.DashLine if branch < 2 else QtCore.Qt.PenStyle.SolidLine
            p.plot(x, w[:, branch], pen=pg.mkPen(BRANCH_COLORS[branch], width=2, style=style))
        raman = G_PEAK_RAMAN / INVERSE_CM
        p.addItem(pg.InfiniteLine(raman, angle=0, pen=pg.mkPen("#2ca02c", style=QtCore.Qt.PenStyle.DotLine)))
        label = pg.TextItem("pic G mesuré (Raman, ≈ 1580 cm⁻¹)", color="#2ca02c", anchor=(0, 1))
        label.setPos(x[0], raman)
        p.addItem(label)
        ticks = [(t * ANGSTROM, name) for t, name in zip(self.path.tick_distances, self.path.tick_labels)]
        p.getAxis("bottom").setTicks([ticks])
        for t, _ in ticks:
            p.addItem(pg.InfiniteLine(t, angle=90, pen=pg.mkPen("#bbb")))
        p.setLabel("left", "ω (cm⁻¹)")
        p.setLabel("bottom", "vecteur d'onde (tirets bleus : hors du plan ; rouge : dans le plan)")
        self.k_marker = pg.InfiniteLine(0, angle=90, pen=pg.mkPen("k", width=1))
        self.mode_marker = pg.ScatterPlotItem(size=12, brush="k")
        p.addItem(self.k_marker)
        p.addItem(self.mode_marker)

    def _draw_heat_capacity(self):
        p = self.heat_plot
        C = heat_capacity(self.grid, TEMPERATURES) * AVOGADRO
        p.plot(TEMPERATURES, C, pen=pg.mkPen("#9467bd", width=2))
        dulong_petit = 3 * constants.k * AVOGADRO
        p.addItem(pg.InfiniteLine(dulong_petit, angle=0, pen=pg.mkPen("k", style=QtCore.Qt.PenStyle.DashLine)))
        text = pg.TextItem("Dulong et Petit : 3R", color="k", anchor=(1, 1))
        text.setPos(TEMPERATURES[-1], dulong_petit)
        p.addItem(text)
        c300 = heat_capacity(self.grid, 300) * AVOGADRO
        p.plot([300], [c300], pen=None, symbol="o", symbolBrush="#9467bd")
        self.c300 = c300
        p.setLabel("left", "C_V (J mol⁻¹ K⁻¹)")
        p.setLabel("bottom", "T (K)")
        p.setYRange(0, 1.1 * dulong_petit)

    # --- animation ----------------------------------------------------------

    def _setup_animation(self):
        p = self.animation_plot
        p.setAspectLocked(True)
        p.setLabel("bottom", "x (Å)")
        p.setLabel("left", "y (Å)")
        bonds = bond_segments(self.model.lattice, N_CELLS) / ANGSTROM
        p.plot(bonds.reshape(-1, 2)[:, 0], bonds.reshape(-1, 2)[:, 1],
               connect="pairs", pen=pg.mkPen("#ddd", width=1))
        self.atoms = pg.ScatterPlotItem(size=11, pen=pg.mkPen("k", width=0.5))
        p.addItem(self.atoms)

    def _select_mode(self):
        i = self.k_slider.value()
        branch = self.branch_box.currentIndex()
        self.k = self.path.k_points[i]
        self.amplitudes, self.omega = mode_amplitudes(self.model, self.k, branch)
        x = self.path.distance[i] * ANGSTROM
        w_cm = self.omega / INVERSE_CM
        self.k_marker.setValue(x)
        self.mode_marker.setData([x], [w_cm])
        energy_mev = constants.hbar * abs(self.omega) / ELECTRONVOLT * 1e3
        wavelength = 2 * np.pi / np.linalg.norm(self.k) / ANGSTROM if np.linalg.norm(self.k) > 0 else np.inf
        self.info.setText(
            f"Mode choisi : {BRANCH_LABELS[branch]} ({BRANCH_NAMES[branch]}) — "
            f"ω = {w_cm:.1f} cm⁻¹ = {abs(self.omega) / (2 * np.pi) / 1e12:.2f} THz, "
            f"ħω = {energy_mev:.1f} meV ; longueur d'onde = "
            f"{'infinie (Γ)' if np.isinf(wavelength) else f'{wavelength:.2f} Å'}.<br>"
            f"Animation ralentie : une période dure {ANIMATION_PERIOD:.0f} s à l'écran. "
            "Couleur : déplacement hors du plan (rouge vers le haut, bleu vers le bas). "
            "Les amplitudes réelles sont de quelques picomètres.<br>"
            f"Chaleur spécifique à 300 K : {self.c300:.1f} J mol⁻¹ K⁻¹, "
            f"soit {self.c300 / (3 * constants.k * AVOGADRO):.0%} de la valeur de Dulong et Petit.")

    def _animate(self):
        if not self.animation_plot.isEnabled() or self.omega == 0:
            phase_time = 0.0
        else:
            elapsed = time.perf_counter() - self.start
            phase_time = elapsed / ANIMATION_PERIOD * 2 * np.pi / abs(self.omega)
        u = displacements(self.positions, self.sublattice, self.k, self.amplitudes,
                          abs(self.omega), phase_time)
        scale = self.amplitude_slider.value() / 100 * (self.model.lattice.a / np.sqrt(3))
        xy = (self.positions + scale * u[:, :2]) / ANGSTROM
        brushes = [pg.mkBrush(_out_of_plane_color(z)) for z in u[:, 2]]
        self.atoms.setData(pos=xy, brush=brushes)


def _out_of_plane_color(z):
    """Blue (down) - grey (in the plane) - red (up), for z in [-1, 1]."""
    z = float(np.clip(z, -1, 1))
    grey = np.array([170, 170, 170])
    target = np.array([214, 39, 40]) if z > 0 else np.array([31, 119, 180])
    return tuple(int(c) for c in grey + abs(z) * (target - grey))
