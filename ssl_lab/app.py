"""Desktop interface."""
import sys
import time
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSettings, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
                               QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QMainWindow, QMessageBox,
                               QProgressBar, QPushButton, QScrollArea, QSpinBox, QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem,
                               QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from . import __version__, export, hardware
from .jobs import JobManager, RUNS, cpu_threads
from .registry import TASKS

THEMES = {
    "dark": dict(bg="#14181d", panel="#1c2229", field="#242c35", line="#323c47", text="#e4e9ee", dim="#98a5b3", accent="#4c9be8", on="#0b1016"),
    "light": dict(bg="#f3f5f8", panel="#ffffff", field="#ffffff", line="#d0d7df", text="#1b2229", dim="#5b6773", accent="#1f6fc4", on="#ffffff"),
}
CURVES = {"dark": ["#5aa9f5", "#f58a5c", "#3ccf9f", "#b48af0", "#ef7088", "#b7bec6"], "light": export.COLORS}
QSS = """
* {{ font-family: 'Segoe UI'; font-size: 13px; color: {text}; }}
QMainWindow, QWidget#page {{ background: {bg}; }}
QScrollArea, QScrollArea > QWidget > QWidget, QStackedWidget {{ background: transparent; border: 0; }}
QFrame#card, QTabWidget::pane, QTreeWidget, QTableWidget, QListWidget {{ background: {panel}; border: 1px solid {line}; border-radius: 6px; }}
QTreeWidget::item {{ padding: 5px 2px; }} QTreeWidget::item:selected, QTableWidget::item:selected, QListWidget::item:selected {{ background: {accent}; color: {on}; }}
QGroupBox {{ border: 1px solid {line}; border-radius: 6px; margin-top: 16px; padding-top: 6px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; color: {dim}; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background: {field}; border: 1px solid {line}; border-radius: 4px; padding: 4px 6px; min-height: 18px; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border: 1px solid {accent}; }}
QComboBox QAbstractItemView {{ background: {field}; selection-background-color: {accent}; }}
QPushButton {{ background: {field}; border: 1px solid {line}; border-radius: 4px; padding: 6px 12px; }}
QPushButton:hover, QPushButton:focus {{ border: 1px solid {accent}; }} QPushButton:disabled {{ color: {dim}; }}
QPushButton#primary {{ background: {accent}; color: {on}; border: 0; font-weight: 600; padding: 8px 18px; }}
QTabBar::tab {{ background: transparent; color: {dim}; padding: 7px 14px; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {text}; border-bottom: 2px solid {accent}; }}
QHeaderView::section {{ background: {panel}; color: {dim}; border: 0; border-bottom: 1px solid {line}; padding: 5px; }}
QTableWidget {{ gridline-color: {line}; }}
QProgressBar {{ background: {field}; border: 1px solid {line}; border-radius: 4px; text-align: center; min-height: 16px; }}
QProgressBar::chunk {{ background: {accent}; border-radius: 3px; }}
QLabel#dim {{ color: {dim}; }} QLabel#title {{ font-size: 20px; font-weight: 600; }}
QScrollBar:vertical {{ background: transparent; width: 10px; }} QScrollBar:horizontal {{ background: transparent; height: 10px; }}
QScrollBar::handle {{ background: {line}; border-radius: 5px; min-height: 30px; min-width: 30px; }} QScrollBar::handle:hover {{ background: {dim}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; border: 0; width: 0; height: 0; }}
QToolTip {{ background: {panel}; color: {text}; border: 1px solid {line}; }}
"""


def label(text, name="", wrap=False):
    w = QLabel(text)
    w.setObjectName(name)
    w.setWordWrap(wrap)
    return w


def fmt(v):
    if isinstance(v, float):
        if not np.isfinite(v):
            return "n/a"
        return f"{int(v):,}" if v == int(v) and abs(v) < 1e12 else f"{v:.5g}"
    return str(v)


class NoScroll:
    def wheelEvent(self, e):  # let the form scroll instead of changing values by accident
        e.ignore()


class DSpin(NoScroll, QDoubleSpinBox):
    def textFromValue(self, v):
        return f"{v:.8g}"


class ISpin(NoScroll, QSpinBox):
    pass


class Combo(NoScroll, QComboBox):
    pass


class Form(QWidget):
    """Parameter editor generated from a Task."""

    def __init__(self, task):
        super().__init__()
        self.task, self.get, self.put = task, {}, {}
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 8, 0)
        if task.presets:
            f = QFormLayout()
            self.preset = Combo()
            self.preset.addItems(task.presets)
            self.preset.textActivated.connect(self.apply_preset)
            f.addRow("Model", self.preset)
            box.addLayout(f)
        groups = {}
        for p in task.params:
            if p.group not in groups:
                g = QGroupBox(p.group) if p.group else QWidget()
                groups[p.group] = QFormLayout(g)
                groups[p.group].setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
                box.addWidget(g)
            w = self.editor(p)
            code = f"  [{p.key}]" if p.group == "Circulation model" else ""
            lab = QLabel(p.label + code)
            groups[p.group].addRow(lab, w)
        box.addStretch()

    def editor(self, p):
        if p.kind in ("number", "int"):
            w = ISpin() if p.kind == "int" else DSpin()
            if p.kind == "number":
                w.setDecimals(13)
                w.setStepType(QDoubleSpinBox.AdaptiveDecimalStepType)
            w.setRange(p.lo, p.hi)
            w.setFixedWidth(150)
            w.setButtonSymbols(QSpinBox.NoButtons)
            w.setSuffix(f" {p.unit}" if p.unit else "")
            w.setValue(p.default)
            w.setToolTip(f"Allowed range: {p.lo:g} to {p.hi:g}")
            self.get[p.key], self.put[p.key] = w.value, w.setValue
        elif p.kind == "choice":
            w = Combo()
            w.addItems(p.choices)
            self.get[p.key], self.put[p.key] = w.currentText, w.setCurrentText
        elif p.kind == "bool":
            w = QCheckBox()
            w.setChecked(p.default)
            self.get[p.key], self.put[p.key] = w.isChecked, w.setChecked
        else:
            e = QLineEdit(p.default)
            self.get[p.key], self.put[p.key] = e.text, e.setText
            if p.kind != "file":
                return e
            w = QWidget()
            h = QHBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            b = QPushButton("Browse")
            b.clicked.connect(lambda: e.setText(QFileDialog.getOpenFileName(self, "Choose a CSV file", "", "CSV (*.csv)")[0] or e.text()))
            h.addWidget(e)
            h.addWidget(b)
        return w

    def apply_preset(self, name):
        self.set(self.task.presets[name])

    def set(self, values):
        for k, v in values.items():
            if k in self.put:
                self.put[k](v)

    def values(self):
        return {k: g() for k, g in self.get.items()}


class PlotCard(pg.PlotWidget):
    def __init__(self, p, th, name):
        super().__init__(background=th["panel"])
        self.setMinimumHeight(290)
        self.setTitle(p["title"], color=th["text"], size="11pt")
        for side, t in (("bottom", p["x"]), ("left", p["y"])):
            self.setLabel(side, t, color=th["dim"])
            self.getAxis(side).setPen(th["line"])
            self.getAxis(side).setTextPen(th["dim"])
            self.getAxis(side).enableAutoSIPrefix(False)
        self.showGrid(x=True, y=True, alpha=0.15)
        n = len(p["curves"])
        self.addLegend(offset=(4, 1), labelTextColor=th["text"], brush=None, colCount=min(n, 3))
        ys = np.concatenate([c[2] for c in p["curves"]])
        ys = ys[np.isfinite(ys)]
        if len(ys):  # leave room above the data so the legend never covers a curve
            lo, hi = ys.min(), ys.max()
            if p["style"] != "line":
                lo, hi = min(lo, 0), max(hi, 0)
            span = (hi - lo) or abs(hi) or 1
            self.setYRange(lo - 0.04 * span, hi + (0.12 + 0.1 * -(-n // 3)) * span, padding=0)
        for i, (label_, x, y) in enumerate(p["curves"]):
            col = CURVES[name][i % 6]
            if p["style"] == "bar":
                w = 0.7 / n
                self.addItem(pg.BarGraphItem(x=x - 0.35 + (i + .5) * w, height=np.nan_to_num(y), width=w * .95, brush=col, pen=None, name=label_))
            elif p["style"] == "step":
                self.plot(x, y[:-1], stepMode="center", fillLevel=0, brush=col + "80", pen=col, name=label_)
            elif "(points)" in label_:
                self.plot(x, y, pen=None, symbol="o", symbolSize=6, symbolBrush=col, symbolPen=None, name=label_)
            else:
                self.plot(x, y, pen=pg.mkPen(col, width=2), name=label_, connect="finite")
        self.tip = pg.TextItem(color=th["text"], fill=th["field"], anchor=(0, 1))
        self.addItem(self.tip, ignoreBounds=True)
        self.tip.hide()
        self.scene().sigMouseMoved.connect(self.hover)

    def hover(self, pos):
        inside = self.getViewBox().sceneBoundingRect().contains(pos)
        self.tip.setVisible(inside)
        if inside:
            q = self.getViewBox().mapSceneToView(pos)
            self.tip.setText(f"x {q.x():.4g}\ny {q.y():.4g}")
            self.tip.setPos(q)


def image_card(im, th):
    w = pg.GraphicsLayoutWidget()
    w.setBackground(th["panel"])
    w.setMinimumHeight(330)
    p = w.addPlot(title=im["title"])
    p.setTitle(im["title"], color=th["text"], size="11pt")
    p.setAspectLocked(True)
    for a in ("bottom", "left"):
        p.getAxis(a).setPen(th["line"])
        p.getAxis(a).setTextPen(th["dim"])
    z = im["data"]
    it = pg.ImageItem(z.T)
    p.addItem(it)
    lo, hi = float(np.nanmin(z)), float(np.nanmax(z))
    bar = pg.ColorBarItem(values=(lo, hi if hi > lo else lo + 1), colorMap=pg.colormap.get("viridis"), interactive=False)
    bar.setImageItem(it, insert_in=p)
    bar.axis.setTextPen(th["dim"])
    return w


def opengl_ok():
    """True when the graphics driver offers OpenGL 2 or later, which the 3D view needs."""
    import ctypes
    from PySide6.QtGui import QOffscreenSurface, QOpenGLContext
    c, f = QOpenGLContext(), QOffscreenSurface()
    f.create()
    if not (c.create() and c.makeCurrent(f)):
        return False
    get = ctypes.windll.opengl32.glGetString
    get.restype = ctypes.c_char_p
    version = get(0x1F02) or b"0"  # GL_VERSION from the driver itself; Qt's format can overstate it
    c.doneCurrent()
    return int(version.split(b".")[0]) >= 2


class View3D(QWidget):
    """Vessel wall as a surface, with a movable colour slice and fast-flow isosurface."""

    def __init__(self, vol, th):
        super().__init__()
        import pyqtgraph.opengl as gl
        self.gl, self.vol = gl, vol
        s = vol["speed"]
        self.c = np.array(s.shape)[::-1] / 2
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        self.axis, self.pos, self.iso, self.wall = Combo(), pg.QtWidgets.QSlider(Qt.Horizontal), pg.QtWidgets.QSlider(Qt.Horizontal), QCheckBox("Wall")
        self.axis.addItems(["Lengthwise slice", "Cross-section"])
        self.pos.setRange(0, 100); self.pos.setValue(50)
        self.iso.setRange(5, 95); self.iso.setValue(85)
        self.wall.setChecked(vol["wall"] is not None)
        self.wall.setEnabled(vol["wall"] is not None)
        self.iso_label = QLabel()
        for w in (self.axis, label("Position"), self.pos, self.iso_label, self.iso, self.wall):
            row.addWidget(w)
        lay.addLayout(row)
        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor(th["bg"])
        self.view.setMinimumHeight(420)
        self.view.setCameraPosition(distance=1.05 * max(s.shape), elevation=22, azimuth=-60)
        lay.addWidget(self.view, 1)
        self.slice = self.isoitem = self.wallitem = None
        if vol["wall"] is not None:
            self.wallitem = self.surface(1.0 - vol["wall"].astype(float), 0.5, (0.75, 0.8, 0.88, 0.16))
            self.view.addItem(self.wallitem)
        self.wall.toggled.connect(lambda on: self.wallitem.setVisible(on))
        self.axis.currentIndexChanged.connect(self.draw_slice)
        self.pos.valueChanged.connect(self.draw_slice)
        self.iso.sliderReleased.connect(self.draw_iso)
        self.draw_slice()
        self.draw_iso()

    def surface(self, a, level, color):
        a = np.ascontiguousarray(np.pad(a, 1).transpose(2, 1, 0))
        v, f = pg.isosurface(a, level)
        m = self.gl.GLMeshItem(meshdata=self.gl.MeshData(v - 0.5, f), smooth=True, shader="balloon" if color[3] < 0.2 else "shaded",
                               color=color, glOptions="additive" if color[3] < 0.2 else "translucent")
        m.translate(*-self.c)
        m.setDepthValue(10 if color[3] < 0.2 else 5)  # draw order: slice, fast-flow surface, wall
        return m

    def draw_iso(self):
        if self.isoitem:
            self.view.removeItem(self.isoitem)
        top = self.vol["speed"].max()
        k = self.iso.value() / 100
        self.iso_label.setText(f"Surface at {k:.0%} of maximum")
        self.isoitem = self.surface(self.vol["speed"], top * k, (0.95, 0.45, 0.2, 0.35))
        self.view.addItem(self.isoitem)

    def draw_slice(self):
        if self.slice:
            self.view.removeItem(self.slice)
        s, k = self.vol["speed"], self.pos.value() / 100
        cross = self.axis.currentIndex() == 1
        i = round(k * (s.shape[2 if cross else 0] - 1))
        z = s[:, :, i] if cross else s[i]
        rgba = np.dstack([export.colormap(np.append(z.ravel(), [0, s.max()])[None])[0, :-2].reshape(*z.shape, 3), np.full(z.shape, 235, np.uint8)])
        if self.vol["wall"] is not None:
            w = self.vol["wall"]
            rgba[(w[:, :, i] if cross else w[i]) > 0] = 0
        self.slice = self.gl.GLImageItem(np.ascontiguousarray(rgba.transpose(1, 0, 2)))
        if cross:  # image x,y -> volume y,z
            self.slice.rotate(90, 1, 0, 0)
            self.slice.rotate(90, 0, 0, 1)
            self.slice.translate(i - self.c[0], -self.c[1], -self.c[2])
        else:
            self.slice.translate(-self.c[0], -self.c[1], i - self.c[2])
        self.view.addItem(self.slice)


class ChartGrid(QWidget):
    """One column when narrow, two when wide."""

    def arrange(self, cols):
        self.cols = cols
        g = self.layout() or QGridLayout(self)
        for i, c in enumerate(self.cards):
            g.addWidget(c, i // cols, i % cols)

    def resizeEvent(self, e):
        cols = 2 if self.width() > 940 and len(self.cards) > 1 else 1
        if cols != self.cols:
            self.arrange(cols)


class ResultView(QTabWidget):
    def __init__(self):
        super().__init__()
        self.job = self.res = None

    def show_job(self, job, th, name):
        self.job, self.res = job, job.result()
        self.clear()
        r = self.res
        if r.plots or r.images:
            page = ChartGrid()
            page.cards = [PlotCard(p, th, name) for p in r.plots] + [image_card(i, th) for i in r.images]
            page.arrange(1)
            sc = QScrollArea()
            sc.setWidgetResizable(True)
            sc.setWidget(page)
            self.addTab(sc, "Charts")
        page = QWidget()
        v = QVBoxLayout(page)
        t = make_table(["Quantity", "Value", "Unit"], [(k, fmt(a), u) for k, (a, u) in r.metrics.items()])
        for n in r.notes:
            v.addWidget(label(n, "dim", True))
        v.addWidget(t, 1)
        self.addTab(page, "Values")
        if r.volume:
            if opengl_ok():
                self.addTab(View3D(r.volume, th), "3D")
            else:
                self.addTab(label("The 3D view needs a graphics driver with OpenGL 2 or later. "
                                  "The charts show the same flow as a slice.", "dim", True), "3D")
        log = pg.QtWidgets.QPlainTextEdit((job.folder / "log.txt").read_text(encoding="utf-8"))
        log.setReadOnly(True)
        self.addTab(log, "Log")


def make_table(head, rows):
    t = QTableWidget(len(rows), len(head))
    t.setHorizontalHeaderLabels(head)
    t.verticalHeader().hide()
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    for i, r in enumerate(rows):
        for j, c in enumerate(r):
            t.setItem(i, j, QTableWidgetItem(c))
    t.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
    for j in range(1, len(head)):
        t.horizontalHeader().setSectionResizeMode(j, QHeaderView.ResizeToContents)
    return t


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Scientific Supercomputing Laboratory {__version__}")
        self.resize(1360, 840)
        self.settings = QSettings("SSL_Lab", "SSL")
        self.theme = self.settings.value("theme", "dark")
        self.jobs = JobManager()
        self.monitor = hardware.Monitor()
        self.forms, self.shown = {}, None
        root = QWidget(objectName="page")
        self.setCentralWidget(root)
        h = QHBoxLayout(root)

        self.nav = QTreeWidget()
        self.nav.setHeaderHidden(True)
        self.nav.setFixedWidth(270)
        self.nav.setRootIsDecorated(False)
        self.nav.setIndentation(12)
        self.items = {}
        groups = {}
        for t in TASKS.values():
            if t.group not in groups:
                g = groups[t.group] = QTreeWidgetItem(self.nav, [t.group])
                g.setFlags(Qt.ItemIsEnabled)
                f = QFont("Segoe UI", 9)
                f.setBold(True)
                g.setFont(0, f)
            self.items[t.id] = QTreeWidgetItem(groups[t.group], [t.title])
            self.items[t.id].setData(0, Qt.UserRole, t.id)
        g = QTreeWidgetItem(self.nav, ["Workspace"])
        g.setFlags(Qt.ItemIsEnabled)
        g.setFont(0, f)
        for k, n in (("#jobs", "Runs"), ("#compare", "Compare results"), ("#hardware", "Hardware monitor")):
            self.items[k] = QTreeWidgetItem(g, [n])
            self.items[k].setData(0, Qt.UserRole, k)
        self.nav.expandAll()
        self.nav.currentItemChanged.connect(lambda it, _: it and it.data(0, Qt.UserRole) and self.open(it.data(0, Qt.UserRole)))
        left = QVBoxLayout()
        left.addWidget(self.nav, 1)
        self.mini = label("", "dim", True)
        left.addWidget(self.mini)
        self.theme_btn = QPushButton()
        self.theme_btn.clicked.connect(self.toggle_theme)
        left.addWidget(self.theme_btn)
        h.addLayout(left)

        self.stack = QStackedWidget()
        h.addWidget(self.stack, 1)
        self.stack.addWidget(self.build_task_page())
        self.stack.addWidget(self.build_jobs_page())
        self.stack.addWidget(self.build_compare_page())
        self.stack.addWidget(self.build_hardware_page())
        self.apply_theme()
        self.nav.setCurrentItem(self.items["beat"])
        self.timer = QTimer(self, interval=200, timeout=self.tick)
        self.timer.start()
        self.hw_timer = QTimer(self, interval=1000, timeout=self.read_hardware)
        self.hw_timer.start()
        self.refresh_jobs()

    # ------------------------------------------------------------ pages
    def build_task_page(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(8, 0, 0, 0)
        self.title, self.about = label("", "title"), label("", "dim", True)
        v.addWidget(self.title)
        v.addWidget(self.about)
        sp = QSplitter()
        v.addWidget(sp, 1)
        side = QWidget()
        s = QVBoxLayout(side)
        s.setContentsMargins(0, 0, 0, 0)
        self.form_area = QScrollArea()
        self.form_area.setWidgetResizable(True)
        self.form_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        s.addWidget(self.form_area, 1)
        row = QHBoxLayout()
        self.threads = ISpin()
        self.threads.setButtonSymbols(QSpinBox.NoButtons)
        self.threads.setRange(0, 2 * cpu_threads())
        self.threads.setSpecialValueText("auto")
        self.threads.setToolTip("Auto uses all CPU threads, shared between runs that overlap")
        row.addWidget(QLabel("Threads"))
        row.addWidget(self.threads, 1)
        self.run_btn = QPushButton("Run", objectName="primary")
        self.run_btn.clicked.connect(self.run)
        row.addWidget(self.run_btn)
        s.addLayout(row)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.state = label("", "dim", True)
        s.addWidget(self.bar)
        s.addWidget(self.state)
        sp.addWidget(side)
        right = QWidget()
        r = QVBoxLayout(right)
        r.setContentsMargins(0, 0, 0, 0)
        self.empty = label("Set the parameters and press Run. The result appears here.", "dim", True)
        self.empty.setAlignment(Qt.AlignCenter)
        self.results = ResultView()
        self.results.hide()
        r.addWidget(self.empty, 1)
        r.addWidget(self.results, 1)
        row = QHBoxLayout()
        row.addStretch()
        self.export_btns = []
        for name, ext in (("CSV", ".csv"), ("Excel", ".xlsx"), ("JSON", ".json"), ("PDF", ".pdf")):
            b = QPushButton(f"Export {name}")
            b.clicked.connect(lambda _=False, e=ext: self.export(e))
            row.addWidget(b)
            self.export_btns.append(b)
        r.addLayout(row)
        sp.addWidget(right)
        side.setMinimumWidth(480)
        sp.setSizes([480, 640])
        sp.setStretchFactor(1, 1)
        return page

    def build_jobs_page(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.addWidget(label("Runs", "title"))
        self.jobs_table = make_table(["Run", "Started", "Status", "Progress", "Message"], [])
        self.jobs_table.doubleClicked.connect(self.open_selected)
        v.addWidget(self.jobs_table, 1)
        row = QHBoxLayout()
        self.job_btns = {}
        for name, fn in (("Open result", self.open_selected), ("Cancel", self.cancel_selected), ("Resume from checkpoint", self.resume_selected),
                         ("Reuse parameters", self.reuse_selected), ("Open run folder", lambda: QDesktopServices.openUrl(
                             QUrl.fromLocalFile(str(self.selected().folder if self.selected() else RUNS))))):
            b = QPushButton(name)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch()
        v.addLayout(row)
        return page

    def build_compare_page(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.addWidget(label("Compare results", "title"))
        v.addWidget(label("Select two or more finished runs of the same kind (Ctrl+click), then press Compare.", "dim"))
        self.cmp_list = QListWidget()
        self.cmp_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.cmp_list.setMaximumHeight(180)
        v.addWidget(self.cmp_list)
        b = QPushButton("Compare")
        b.clicked.connect(self.compare)
        v.addWidget(b, 0, Qt.AlignLeft)
        self.cmp_out = QScrollArea()
        self.cmp_out.setWidgetResizable(True)
        v.addWidget(self.cmp_out, 1)
        return page

    def build_hardware_page(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.addWidget(label("Hardware monitor", "title"))
        self.hist = {k: [np.nan] * 120 for k in ("cpu", "ram", "gpu", "gmem")}
        self.hw_plots = QGridLayout()
        v.addLayout(self.hw_plots, 1)
        self.cores = label("", "dim", True)
        v.addWidget(self.cores)
        t = make_table(["Item", "Detected"], hardware.describe())
        t.setMaximumHeight(330)
        t.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        t.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        v.addWidget(t)
        return page

    # ------------------------------------------------------------ theme
    def toggle_theme(self):
        self.theme = "light" if self.theme == "dark" else "dark"
        self.settings.setValue("theme", self.theme)
        self.apply_theme()

    def apply_theme(self):
        th = THEMES[self.theme]
        QApplication.instance().setStyleSheet(QSS.format(**th))
        self.theme_btn.setText("Light theme" if self.theme == "dark" else "Dark theme")
        while self.hw_plots.count():
            self.hw_plots.takeAt(0).widget().deleteLater()
        self.hw_curves = {}
        for i, (k, t) in enumerate((("cpu", "CPU use (%)"), ("ram", "RAM use (%)"), ("gpu", "GPU use, busiest engine (%)"), ("gmem", "GPU memory in use (GB, shared + dedicated)"))):
            w = pg.PlotWidget(background=th["panel"])
            w.setTitle(t, color=th["text"], size="10pt")
            for a in ("bottom", "left"):
                w.getAxis(a).setPen(th["line"]); w.getAxis(a).setTextPen(th["dim"])
            w.setMouseEnabled(False, False)
            w.setXRange(-120, 0)
            if k != "gmem":
                w.setYRange(0, 100)
            else:
                w.setLimits(yMin=0)
            self.hw_curves[k] = w.plot(pen=pg.mkPen(CURVES[self.theme][i], width=2))
            self.hw_plots.addWidget(w, i // 2, i % 2)
        if self.shown and self.results.isVisibleTo(self):
            self.results.show_job(self.shown, th, self.theme)
        if self.cmp_out.widget():
            self.compare()

    # ------------------------------------------------------------ actions
    def open(self, key):
        if key.startswith("#"):
            self.stack.setCurrentIndex(["#jobs", "#compare", "#hardware"].index(key) + 1)
            self.refresh_jobs()
            return
        self.task = TASKS[key]
        self.stack.setCurrentIndex(0)
        self.title.setText(self.task.title)
        self.about.setText(self.task.about)
        if key not in self.forms:
            self.forms[key] = Form(self.task)
        if self.form_area.widget() is not self.forms[key]:
            self.form_area.takeWidget()
            self.form_area.setWidget(self.forms[key])
        mine = [j for j in self.jobs.jobs if j.info["task"] == key]
        done = [j for j in mine if j.status == "done"]
        self.show_result(done[-1] if done else None)
        self.update_state()

    def show_result(self, job):
        self.shown = job
        self.results.setVisible(bool(job))
        self.empty.setVisible(not job)
        for b in self.export_btns:
            b.setEnabled(bool(job))
        if job:
            self.results.show_job(job, THEMES[self.theme], self.theme)

    def run(self):
        f = self.forms[self.task.id]
        self.jobs.submit(self.task.id, self.task.title, f.values(), self.threads.value())
        self.update_state()
        self.refresh_jobs()

    def export(self, ext):
        name = f"{self.shown.info['title'].replace(':', '')} {self.shown.info['id']}{ext}"
        path, _ = QFileDialog.getSaveFileName(self, "Export", str(Path.home() / "Documents" / name), f"*{ext}")
        if path:
            try:
                export.WRITERS[ext](self.results.res, self.shown.info, path)
                self.state.setText(f"Saved {path}")
            except OSError as e:
                QMessageBox.warning(self, "Export failed", f"The file could not be written. Close it if it is open elsewhere.\n\n{e}")

    def selected(self):
        r = self.jobs_table.currentRow()
        return self.jobs.jobs[::-1][r] if 0 <= r < len(self.jobs.jobs) else None

    def open_selected(self):
        j = self.selected()
        if j and j.status == "done":
            self.nav.setCurrentItem(self.items[j.info["task"]])
            self.show_result(j)

    def cancel_selected(self):
        j = self.selected()
        if j and j.status in ("running", "queued"):
            self.jobs.cancel(j)
            self.refresh_jobs()

    def resume_selected(self):
        j = self.selected()
        if j and j.resumable:
            self.jobs.resume(j)
            self.refresh_jobs()
        elif j:
            QMessageBox.information(self, "No checkpoint", "Only a stopped run that has saved a checkpoint can resume. Checkpoints are saved every 20 seconds "
                                    "by the flow, circulation ensemble and Monte Carlo runs.")

    def reuse_selected(self):
        j = self.selected()
        if j:
            self.nav.setCurrentItem(self.items[j.info["task"]])
            self.forms[j.info["task"]].set(j.info["params"])

    def compare(self):
        sel = [self.cmp_list.item(i).data(Qt.UserRole) for i in range(self.cmp_list.count()) if self.cmp_list.item(i).isSelected()][::-1]
        if len(sel) < 2 or len({j.info["task"] for j in sel}) > 1:
            self.cmp_out.setWidget(label("Select at least two runs of the same kind.", "dim"))
            return
        res = [j.result() for j in sel]
        names = [f"{chr(65 + i)}" for i in range(len(sel))]
        page = QWidget()
        v = QVBoxLayout(page)
        for n, j in zip(names, sel):
            v.addWidget(label(f"{n}: {j.info['id']}"))
        diff = [k for k in sel[0].info["params"] if len({str(j.info["params"].get(k)) for j in sel}) > 1]
        rows = [(f"Parameter {k}", *[fmt(j.info["params"].get(k)) for j in sel], "") for k in diff]
        keys = [k for k in res[0].metrics if all(k in r.metrics for r in res)]
        for k in keys:
            a = [r.metrics[k][0] for r in res]
            rows.append((f"{k} ({res[0].metrics[k][1]})" if res[0].metrics[k][1] else k, *map(fmt, a), f"{100 * (a[-1] / a[0] - 1):+.1f}%" if a[0] else ""))
        t = make_table(["", *names, f"{names[-1]} vs A"], rows)
        t.setMinimumHeight(min(520, 40 + 31 * len(rows)))
        v.addWidget(t)
        for p in res[0].plots:
            cur = [(f"{n} {c[0]}", c[1], c[2]) for n, r in zip(names, res) for q in r.plots if q["title"] == p["title"] for c in q["curves"]]
            v.addWidget(PlotCard({**p, "curves": cur}, THEMES[self.theme], self.theme))
        self.cmp_out.setWidget(page)

    # ------------------------------------------------------------ periodic updates
    def tick(self):
        changed = self.jobs.poll()
        for j in changed:
            if j.status == "done" and j.info["task"] == self.task.id:
                self.show_result(j)
        if changed:
            self.refresh_jobs()
        elif self.stack.currentIndex() == 1 and self.jobs.running():
            self.refresh_jobs(only_live=True)
        self.update_state()

    def update_state(self):
        mine = [j for j in self.jobs.jobs if j.info["task"] == self.task.id and j.status != "interrupted"]
        if not mine:
            self.bar.setValue(0)
            self.state.setText("")
            return
        j = mine[-1]
        self.bar.setValue(int(1000 * j.fraction))
        text = {"running": j.message or "Starting", "queued": "Waiting for a free slot", "done": "Finished", "failed": f"Failed. {j.message}",
                "cancelled": "Cancelled"}[j.status]
        if j.status != "done" or not self.state.text().startswith("Saved"):
            self.state.setText(text)

    def refresh_jobs(self, only_live=False):
        t, rows = self.jobs_table, self.jobs.jobs[::-1]
        if not only_live:
            t.setRowCount(len(rows))
            sel = {id(self.cmp_list.item(i).data(Qt.UserRole)) for i in range(self.cmp_list.count()) if self.cmp_list.item(i).isSelected()}
            self.cmp_list.clear()
            for j in rows:
                if j.status == "done":
                    it = pg.QtWidgets.QListWidgetItem(f"{j.info['title']}   {j.info['id']}")
                    it.setData(Qt.UserRole, j)
                    self.cmp_list.addItem(it)
                    it.setSelected(id(j) in sel)
        for i, j in enumerate(rows):
            if only_live and j.status not in ("running", "queued"):
                continue
            d = j.info["id"]
            for c, s in enumerate((j.info["title"], f"{d[:4]}-{d[4:6]}-{d[6:8]} {d[9:11]}:{d[11:13]}", j.status, f"{j.fraction:.0%}", j.message)):
                t.setItem(i, c, QTableWidgetItem(s))

    def read_hardware(self):
        r = self.monitor.read()
        G = 2 ** 30
        mem = None if r["gpu_shared"] is None else (r["gpu_shared"] + (r["gpu_dedicated"] or 0)) / G
        for k, v in (("cpu", r["cpu"]), ("ram", 100 * r["ram_used"] / r["ram_total"]), ("gpu", r["gpu"]), ("gmem", mem)):
            self.hist[k] = self.hist[k][1:] + [np.nan if v is None else v]
            self.hw_curves[k].setData(np.arange(-119, 1), np.array(self.hist[k]), connect="finite")
        g = "not available" if r["gpu"] is None else f"{r['gpu']:.0f}%"
        self.mini.setText(f"CPU {r['cpu']:.0f}%   GPU {g}\nRAM {r['ram_used'] / G:.1f} of {r['ram_total'] / G:.1f} GB"
                          + ("" if mem is None else f"\nGPU memory {mem:.2f} GB"))
        self.cores.setText("Per thread: " + "  ".join(f"{i}: {c:.0f}%" for i, c in enumerate(r["cores"])))

    def closeEvent(self, e):
        if self.jobs.running() and QMessageBox.question(self, "Runs in progress", "Closing stops the running simulations. Runs with a checkpoint "
                                                        "can resume later. Close now?") != QMessageBox.Yes:
            e.ignore()
            return
        self.timer.stop()
        self.jobs.shutdown()
        e.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    pg.setConfigOptions(antialias=True)
    w = Window()
    w.show()
    return app.exec()
