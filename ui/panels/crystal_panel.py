"""v1 panel: real-space crystal, reciprocal lattice and Brillouin zone, diffraction.

No physics here: every number comes from core.lattice.
"""

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtWidgets

from core.lattice import (
    atom_positions,
    bond_segments,
    brillouin_zone,
    diffraction_pattern,
    honeycomb_lattice,
    nearest_neighbor_vectors,
)
from core.units import ANGSTROM

SITE_COLORS = ("#1f77b4", "#d62728")  # sites A and B
N_CELLS = 3


def _square_plot(title, unit):
    plot = pg.PlotWidget(title=title)
    plot.setAspectLocked(True)
    plot.setLabel("bottom", f"x ({unit})")
    plot.setLabel("left", f"y ({unit})")
    plot.showGrid(x=True, y=True, alpha=0.15)
    return plot


class CrystalPanel(QtWidgets.QWidget):
    def __init__(self, state):
        super().__init__()
        self.real_plot = _square_plot("Cristal (espace réel)", "Å")
        self.reciprocal_plot = _square_plot("Réseau réciproque et zone de Brillouin", "Å⁻¹")
        self.diffraction_plot = _square_plot("Diffraction (incidence normale)", "Å⁻¹")
        self.real_legend = self.real_plot.addLegend(offset=(5, 5))
        self.info = QtWidgets.QLabel()
        self.info.setWordWrap(True)

        plots = QtWidgets.QHBoxLayout()
        for plot in (self.real_plot, self.reciprocal_plot, self.diffraction_plot):
            plots.addWidget(plot)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(plots, stretch=1)
        layout.addWidget(self.info)

        state.material_changed.connect(self.update_material)
        self.update_material(state.material)

    def update_material(self, material):
        lattice = honeycomb_lattice(material.lattice_constant)
        self._draw_real_space(lattice, material)
        bz = brillouin_zone(lattice)
        self._draw_reciprocal(lattice, bz)
        pattern = self._draw_diffraction(lattice, material)
        self._write_info(lattice, bz, pattern, material)

    # --- drawing (display units: Å and Å⁻¹) ---------------------------------

    def _draw_real_space(self, lattice, material):
        p = self.real_plot
        p.clear()
        self.real_legend.clear()
        bonds = bond_segments(lattice, N_CELLS) / ANGSTROM
        p.plot(bonds.reshape(-1, 2)[:, 0], bonds.reshape(-1, 2)[:, 1],
               connect="pairs", pen=pg.mkPen("#888", width=1))
        positions, sublattice = atom_positions(lattice, N_CELLS)
        positions = positions / ANGSTROM
        for site in (0, 1):
            xy = positions[sublattice == site]
            p.plot(xy[:, 0], xy[:, 1], pen=None, symbol="o", symbolSize=10,
                   symbolBrush=SITE_COLORS[site],
                   name=f"{'AB'[site]} : {material.site_labels[site]}")
        for vector, label in ((lattice.a1, "a₁"), (lattice.a2, "a₂")):
            v = vector / ANGSTROM
            p.plot([0, v[0]], [0, v[1]], pen=pg.mkPen("k", width=3))
            text = pg.TextItem(label, color="k", anchor=(0, 1))
            text.setPos(*v)
            p.addItem(text)

    def _draw_reciprocal(self, lattice, bz):
        p = self.reciprocal_plot
        p.clear()
        b1, b2 = lattice.b1 * ANGSTROM, lattice.b2 * ANGSTROM
        n = np.arange(-2, 3)
        points = np.array([i * b1 + j * b2 for i in n for j in n])
        p.plot(points[:, 0], points[:, 1], pen=None, symbol="o", symbolSize=7,
               symbolBrush="k")
        hexagon = np.vstack([bz.vertices, bz.vertices[:1]]) * ANGSTROM
        p.plot(hexagon[:, 0], hexagon[:, 1], pen=pg.mkPen("#2ca02c", width=2))
        for vector, label in ((b1, "b₁"), (b2, "b₂")):
            p.plot([0, vector[0]], [0, vector[1]], pen=pg.mkPen("#9467bd", width=2))
            text = pg.TextItem(label, color="#9467bd", anchor=(0, 1))
            text.setPos(*vector)
            p.addItem(text)
        for point, label in ((bz.gamma, "Γ"), (bz.k, "K"), (bz.k_prime, "K'"), (bz.m, "M")):
            xy = point * ANGSTROM
            p.plot([xy[0]], [xy[1]], pen=None, symbol="o", symbolSize=6,
                   symbolBrush="#d62728")
            text = pg.TextItem(label, color="#d62728", anchor=(-0.2, 1.1))
            text.setPos(*xy)
            p.addItem(text)

    def _draw_diffraction(self, lattice, material):
        p = self.diffraction_plot
        p.clear()
        g_max = 2.01 * np.linalg.norm(lattice.b1)
        pattern = diffraction_pattern(lattice, material.site_atomic_numbers, g_max)
        g = pattern.g_vectors * ANGSTROM
        sizes = 6 + 14 * np.sqrt(pattern.intensities)
        p.plot([0], [0], pen=None, symbol="o", symbolSize=20, symbolBrush="#444")
        p.plot(g[:, 0], g[:, 1], pen=None, symbol="o", symbolSize=sizes,
               symbolBrush="#ff7f0e")
        return pattern

    def _write_info(self, lattice, bz, pattern, material):
        d = np.unique(np.round(pattern.d_spacings / ANGSTROM, 3))[::-1]
        d_nn = np.linalg.norm(nearest_neighbor_vectors(lattice)[0]) / ANGSTROM
        self.info.setText(
            f"<b>{material.name}</b> — a = {lattice.a / ANGSTROM:.3f} Å "
            f"(source : {material.source}) ; distance A–B = {d_nn:.3f} Å<br>"
            f"|b₁| = |b₂| = {np.linalg.norm(lattice.b1) * ANGSTROM:.3f} Å⁻¹ ; "
            f"|ΓK| = {np.linalg.norm(bz.k) * ANGSTROM:.3f} Å⁻¹ ; "
            f"|ΓM| = {np.linalg.norm(bz.m) * ANGSTROM:.3f} Å⁻¹<br>"
            f"Anneaux de diffraction : d = {', '.join(f'{x:.3f}' for x in d)} Å. "
            f"<i>Taille des taches ∝ |S(G)| avec f = Z (sans facteur de forme "
            f"atomique) : les intensités relatives ne sont pas quantitatives.</i>"
        )
