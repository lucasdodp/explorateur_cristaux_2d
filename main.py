"""Entry point: python main.py"""

import sys
from pathlib import Path

import pyqtgraph as pg
from PyQt6 import QtGui, QtWidgets

from ui.main_window import MainWindow

ICON = Path(__file__).resolve().parent / "ui" / "assets" / "logo.ico"


def main():
    if sys.platform == "win32":
        # Own taskbar entry and icon, instead of grouping under python.exe.
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ec2d.explorateur")
    app = QtWidgets.QApplication(sys.argv)
    app.setWindowIcon(QtGui.QIcon(str(ICON)))
    pg.setConfigOptions(antialias=True, background="w", foreground="k")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
