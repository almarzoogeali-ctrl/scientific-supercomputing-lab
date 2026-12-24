"""Runs a few tasks in the real interface and saves pictures of it. Usage: screenshots.py FOLDER"""
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    os.environ["SSL_DATA"] = tempfile.mkdtemp(prefix="ssl_shots_")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    from PySide6.QtWidgets import QApplication
    from ssl_lab import app
    q = QApplication(sys.argv[:1])
    q.setStyle("Fusion")
    app.pg.setConfigOptions(antialias=True)
    w = app.Window()
    w.show()

    def spin(sec):
        end = time.time() + sec
        while time.time() < end:
            q.processEvents()
            time.sleep(0.01)

    def go(task, preset=None, **over):
        w.nav.setCurrentItem(w.items[task])
        f = w.forms[task]
        if preset:
            f.preset.setCurrentText(preset)
            f.apply_preset(preset)
        f.set(over)
        w.run()
        while w.jobs.jobs[-1].status in ("running", "queued"):
            spin(0.1)
        print(task, w.jobs.jobs[-1].status, w.jobs.jobs[-1].message)
        spin(1)

    def shot(name):
        spin(0.5)
        w.grab().save(str(out / f"{name}.png"))
    if w.theme != "dark":
        w.toggle_theme()
    go("beat", "DILV with L-TGA, no pulmonary stenosis")
    go("beat", "DILV with L-TGA and pulmonary stenosis")
    shot("1_beat_dark")
    w.nav.setCurrentItem(w.items["#compare"])
    for i in range(2):
        w.cmp_list.item(i).setSelected(True)
    w.compare()
    shot("2_compare")
    go("tube3d", n=32)
    w.results.setCurrentIndex(2)
    shot("3_tube_3d")
    w.nav.setCurrentItem(w.items["#hardware"])
    spin(12)
    shot("4_hardware")
    w.toggle_theme()
    go("sobol", "DILV with L-TGA and pulmonary stenosis", output="Aortic saturation", log2n=7)
    shot("5_sobol_light")
    go("vessel")
    shot("6_vessel_light")
    w.toggle_theme()
    w.close()


if __name__ == "__main__":
    main()
