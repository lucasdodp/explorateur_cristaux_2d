"""Shared state of the application, broadcast to the panels by Qt signals."""

from PyQt6 import QtCore

from core.materials import GRAPHENE, MATERIALS


class AppState(QtCore.QObject):
    """Holds the selected material; panels listen to `material_changed`."""

    material_changed = QtCore.pyqtSignal(object)  # emits a core.materials.Material

    def __init__(self):
        super().__init__()
        self.material = GRAPHENE

    def set_material(self, name):
        self.material = MATERIALS[name]
        self.material_changed.emit(self.material)
