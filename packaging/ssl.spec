# Two programs share one folder: SSL.exe (interface) and SSL-cli.exe (command line).
from pathlib import Path
root = Path(SPECPATH).parent
a = Analysis([str(root / "packaging/launch.py")], pathex=[str(root)],
             binaries=[(str(root / "ssl_lab/sslcore.dll"), "ssl_lab")],
             datas=[(str(root / "demos/demos.json"), "demos")],
             hiddenimports=["pyqtgraph.opengl", "OpenGL.platform.win32"],
             excludes=["tkinter", "matplotlib", "IPython", "PySide6.QtQml", "PySide6.QtQuick"])
pyz = PYZ(a.pure)
exes = [EXE(pyz, a.scripts, exclude_binaries=True, name=n, console=c) for n, c in (("SSL", False), ("SSL-cli", True))]
COLLECT(*exes, a.binaries, a.datas, name="SSL")
