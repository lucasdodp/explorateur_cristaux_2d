"""v3 panel: electronic bands and density of states of graphene and MoS2.

No physics here: bands, Fermi velocity, gaps and density of states come from
core.bands; this file only draws them.
"""

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtWidgets

from core.bands import (
    FERMI_VELOCITY_MEASURED,
    GRAPHENE_HOPPING,
    MOS2_LIU_2013,
    density_of_states,
    fermi_velocity,
    graphene_bands,
    mos2_bands,
)
from core.lattice import brillouin_zone, cell_area, honeycomb_lattice, k_path, uniform_k_grid
from core.units import ANGSTROM, ELECTRONVOLT

EV = ELECTRONVOLT
VALENCE, CONDUCTION, OTHER = "#1f77b4", "#d62728", "#999999"
DOS_PER_EV_CM2 = ELECTRONVOLT * 1e-4  # g in 1/(J m^2) times this = states / (eV cm^2)


class BandPanel(QtWidgets.QWidget):
    def __init__(self, state):
        super().__init__()
        self.material = state.material
        self.band_plot = pg.PlotWidget(title="Bandes d'énergie")
        self.dos_plot = pg.PlotWidget(title="Densité d'états")
        self.dos_plot.setYLink(self.band_plot)
        self.info = QtWidgets.QLabel()
        self.info.setWordWrap(True)

        self.hopping_box = QtWidgets.QDoubleSpinBox()
        self.hopping_box.setRange(2.0, 3.5)
        self.hopping_box.setSingleStep(0.05)
        self.hopping_box.setSuffix(" eV")
        self.hopping_box.setValue(GRAPHENE_HOPPING / EV)
        self.gap_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.gap_slider.setRange(0, 200)  # Delta in units of 0.01 eV
        self.gap_label = QtWidgets.QLabel()
        self.soc_box = QtWidgets.QCheckBox("couplage spin-orbite (λ = 0,073 eV)")
        self.soc_box.setChecked(True)

        self.graphene_controls = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(self.graphene_controls)
        form.addRow("Saut t entre premiers voisins", self.hopping_box)
        gap_row = QtWidgets.QHBoxLayout()
        gap_row.addWidget(self.gap_slider)
        gap_row.addWidget(self.gap_label)
        form.addRow("Écart d'énergie Δ entre les sites A et B", gap_row)
        self.mos2_controls = QtWidgets.QWidget()
        QtWidgets.QHBoxLayout(self.mos2_controls).addWidget(self.soc_box)

        plots = QtWidgets.QHBoxLayout()
        plots.addWidget(self.band_plot, stretch=3)
        plots.addWidget(self.dos_plot, stretch=1)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(plots, stretch=1)
        layout.addWidget(self.graphene_controls)
        layout.addWidget(self.mos2_controls)
        layout.addWidget(self.info)

        self.hopping_box.valueChanged.connect(self.redraw)
        self.gap_slider.valueChanged.connect(self.redraw)
        self.soc_box.toggled.connect(self.redraw)
        state.material_changed.connect(self.update_material)
        self.update_material(state.material)

    def update_material(self, material):
        self.material = material
        self.lattice = honeycomb_lattice(material.lattice_constant)
        is_graphene = material.name == "Graphene"
        self.graphene_controls.setVisible(is_graphene)
        self.mos2_controls.setVisible(not is_graphene)
        bz = brillouin_zone(self.lattice)
        if is_graphene:
            self.path = k_path([bz.gamma, bz.m, bz.k, bz.gamma], ("Γ", "M", "K", "Γ"), 200)
        else:  # path of Liu et al. (2013), Fig. 3
            self.path = k_path([bz.gamma, bz.k, bz.m, bz.gamma], ("Γ", "K", "M", "Γ"), 200)
        self.grid = uniform_k_grid(self.lattice, 300 if is_graphene else 150)
        self.redraw()

    # --- drawing ------------------------------------------------------------

    def redraw(self):
        self.band_plot.clear()
        self.dos_plot.clear()
        if self.material.name == "Graphene":
            self._draw_graphene()
        else:
            self._draw_mos2()
        ticks = [(t * ANGSTROM, name) for t, name in zip(self.path.tick_distances, self.path.tick_labels)]
        self.band_plot.getAxis("bottom").setTicks([ticks])
        for t, _ in ticks:
            self.band_plot.addItem(pg.InfiniteLine(t, angle=90, pen=pg.mkPen("#bbb")))
        self.band_plot.setLabel("left", "E (eV)")
        self.band_plot.setLabel("bottom", "vecteur d'onde")
        self.dos_plot.setLabel("bottom", "g(E) (états eV⁻¹ cm⁻²)")

    def _draw_graphene(self):
        t = self.hopping_box.value() * EV
        delta = self.gap_slider.value() / 100 * EV
        self.gap_label.setText(f"Δ = {delta / EV:.2f} eV")
        x = self.path.distance * ANGSTROM
        bands = graphene_bands(self.path.k_points, self.lattice, t, delta) / EV
        self.band_plot.plot(x, bands[:, 0], pen=pg.mkPen(VALENCE, width=2))
        self.band_plot.plot(x, bands[:, 1], pen=pg.mkPen(CONDUCTION, width=2))
        self.band_plot.addItem(pg.InfiniteLine(0, angle=0, pen=pg.mkPen("k", style=QtCore.Qt.PenStyle.DashLine)))
        grid_bands = graphene_bands(self.grid, self.lattice, t, delta)
        edges = np.linspace(-3.1 * t, 3.1 * t, 250)
        centres, g = density_of_states(grid_bands, cell_area(self.lattice), edges, spin_degeneracy=2)
        self.dos_plot.plot(g * DOS_PER_EV_CM2, centres / EV, pen=pg.mkPen("k", width=1.5))
        v_f = fermi_velocity(self.lattice, t)
        gap_text = (f"gap en K = Δ = {delta / EV:.2f} eV : A et B ne sont plus équivalents, "
                    "les bandes ne se touchent plus." if delta > 0 else
                    "Δ = 0 (graphène) : les deux bandes se touchent en K et K′ (points de Dirac).")
        self.info.setText(
            f"<b>Graphène</b>, liaisons fortes aux premiers voisins (t = 2,8 eV : Castro Neto et al., "
            f"2009). Ligne pointillée : niveau de Fermi du graphène neutre (E = 0).<br>{gap_text}<br>"
            f"Vitesse de Fermi (pente en K, Δ = 0) : v_F = {v_f:.3e} m/s, soit "
            f"{(v_f / FERMI_VELOCITY_MEASURED - 1):+.1%} par rapport à la valeur mesurée "
            f"(≈ 10⁶ m/s, Novoselov et al. 2005).")

    def _draw_mos2(self):
        soc = self.soc_box.isChecked()
        x = self.path.distance * ANGSTROM
        bands = mos2_bands(self.path.k_points, MOS2_LIU_2013, soc) / EV  # (n_k, spin, band)
        colors = (VALENCE, CONDUCTION, OTHER)
        for spin, style in ((0, QtCore.Qt.PenStyle.SolidLine), (1, QtCore.Qt.PenStyle.DashLine)):
            if spin == 1 and not soc:
                break
            for band in range(3):
                self.band_plot.plot(x, bands[:, spin, band],
                                    pen=pg.mkPen(colors[band], width=2, style=style))
        grid_bands = mos2_bands(self.grid, MOS2_LIU_2013, soc)
        edges = np.linspace(-1.2 * EV, 4.0 * EV, 260)
        centres, g = density_of_states(grid_bands, cell_area(self.lattice), edges, spin_degeneracy=1)
        self.dos_plot.plot(g * DOS_PER_EV_CM2, centres / EV, pen=pg.mkPen("k", width=1.5))
        k_index = 200  # K on the path Gamma-K-M-Gamma
        top_valence = bands[:, :, 0].max(axis=1)
        bottom_conduction = bands[:, :, 1].min(axis=1)
        gap_k = bottom_conduction[k_index] - top_valence[k_index]
        vbm_at = self.path.distance[np.argmax(top_valence)]
        where = "en K" if np.isclose(vbm_at, self.path.distance[k_index]) else "en Γ"
        gamma_above_k = (top_valence[0] - top_valence[k_index]) * 1000  # meV
        self.band_plot.addItem(pg.InfiniteLine(top_valence.max(), angle=0,
                                               pen=pg.mkPen("k", style=QtCore.Qt.PenStyle.DashLine)))
        soc_text = ("Spin ↑ : trait plein ; spin ↓ : tirets. La bande de valence est séparée en K "
                    f"de {(bands[k_index, 0, 0] - bands[k_index, 1, 0]):.3f} eV (2λ)."
                    if soc else "Sans spin-orbite, les deux spins ont la même énergie.")
        self.info.setText(
            f"<b>MoS₂</b>, modèle à trois bandes (orbitales d du Mo) : {MOS2_LIU_2013.source}. "
            f"Bleu : bande de valence (pleine) ; rouge : bande de conduction.<br>"
            f"Gap en K = {gap_k:.3f} eV ; maximum de la bande de valence {where}"
            f"{' : gap direct en K' if where == 'en K' else f' ({gamma_above_k:.1f} meV au-dessus de K : limite du modèle sans spin-orbite)'}. "
            f"{soc_text}<br>Le pic de photoluminescence mesuré (1,90 eV, Mak et al. 2010) est un "
            "exciton : ce n'est pas le gap du modèle.")
