# Two programs share one folder: SSL.exe (interface) and SSL-cli.exe (command line).
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files
root = Path(SPECPATH).parent
a = Analysis([str(root / "packaging/launch.py")], pathex=[str(root)],
             binaries=[(str(root / "ssl_lab" / f), "ssl_lab") for f in ("sslcore.dll", "vcomp140.dll")],
             datas=[(str(root / "demos/demos.json"), "demos")] + collect_data_files("scipy.stats", includes=["*.npz"]),
             hiddenimports=["pyqtgraph.opengl", "OpenGL.platform.win32"],
             excludes=["tkinter", "matplotlib", "IPython", "PySide6.QtQml", "PySide6.QtQuick"])
pyz = PYZ(a.pure)
exes = [EXE(pyz, a.scripts, exclude_binaries=True, name=n, console=c) for n, c in (("SSL", False), ("SSL-cli", True))]
COLLECT(*exes, a.binaries, a.datas, name="SSL")
