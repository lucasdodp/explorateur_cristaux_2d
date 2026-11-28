"""Main window: material selector and one tab per version."""

from PyQt6 import QtWidgets

from core.materials import MATERIALS
from ui.panels.band_panel import BandPanel
from ui.panels.crystal_panel import CrystalPanel
from ui.panels.phonon_panel import PhononPanel
from ui.state import AppState


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Explorateur des cristaux 2D")
        self.state = AppState()

        selector = QtWidgets.QComboBox()
        selector.addItems(MATERIALS.keys())
        selector.currentTextChanged.connect(self.state.set_material)
        toolbar = self.addToolBar("Matériau")
        toolbar.addWidget(QtWidgets.QLabel(" Matériau : "))
        toolbar.addWidget(selector)

        tabs = QtWidgets.QTabWidget()
        tabs.addTab(CrystalPanel(self.state), "① Cristal")
        tabs.addTab(PhononPanel(self.state), "② Phonons")
        tabs.addTab(BandPanel(self.state), "③ Bandes")
        self.setCentralWidget(tabs)
        self.resize(1400, 700)
