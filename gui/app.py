import csv, datetime, json, os, subprocess, sys, tempfile
import numpy as np, yaml
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSplitter, QTableWidget,
                               QTableWidgetItem, QTabWidget, QTextBrowser, QTextEdit, QVBoxLayout, QWidget, QGridLayout, QFrame)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import algorithms, plants                                           # noqa: registers every plugin
from core.optimizer_base import REGISTRY
from core.runner import Runner, StopRule
from core.experiment import make_variants, run_experiment, summarize, verdict, save_experiment
from plants.base import PLANTS
from codegen.generator import (DEFAULT_PINS, build_sketch, offline_hardware_block, llm_hardware_block, export_sketch)
from codegen.checks import run_checks, all_passed
from gui.widgets import Job, spin, ispin, note, decimals_for
from gui.guide import guide_html

pg.setConfigOption("background", "w"); pg.setConfigOption("foreground", "#374151"); pg.setConfigOption("antialias", True)
BLUE, ORANGE, GREEN, RED, GREY = "#2563eb", "#ea580c", "#16a34a", "#dc2626", "#6b7280"

STYLE = """
* { font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif; font-size: 13px; color: #1f2937; }
QMainWindow { background: #f3f5fa; }
QWidget#page, QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }
QTabWidget::pane { border: 0; background: #f3f5fa; }
QTabBar { background: white; }
QTabBar::tab { background: transparent; padding: 11px 18px; margin: 0 2px; color: #6b7280; border-bottom: 3px solid transparent; }
QTabBar::tab:hover { color: #1d4ed8; }
QTabBar::tab:selected { color: #1d4ed8; font-weight: 600; border-bottom: 3px solid #2563eb; }
QTabBar::tab:disabled { color: #c3c8d2; }
QFrame#header { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #1e3a8a, stop:1 #2563eb); }
QFrame#header QLabel { color: white; background: transparent; }
QFrame#header QLabel#chip { background: rgba(255,255,255,0.20); border-radius: 12px; padding: 5px 14px; color: white; font-weight: 600; }
QFrame#card, QFrame#hero { background: white; border: 1px solid #e3e8ef; border-radius: 12px; }
QFrame#hero { background: #eef4ff; border: 1px solid #cfe0ff; }
QFrame#card QLabel, QFrame#hero QLabel { background: transparent; border: none; }
QLabel#kpiTitle { color: #6b7280; font-size: 11px; font-weight: 600; }
QLabel#kpiValue { font-size: 26px; font-weight: 700; color: #111827; }
QLabel#kpiSub { color: #6b7280; font-size: 11px; }
QGroupBox { background: white; border: 1px solid #e3e8ef; border-radius: 12px; margin-top: 16px; padding: 16px 12px 10px 12px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 14px; padding: 0 6px; color: #1d4ed8; background: #f3f5fa; border-radius: 4px; }
QGroupBox QLabel { background: transparent; font-weight: 400; }
QDoubleSpinBox, QSpinBox, QComboBox, QLineEdit { border: 1px solid #cfd6e0; border-radius: 7px; padding: 5px 8px; background: white; }
QDoubleSpinBox::up-button, QSpinBox::up-button { subcontrol-origin: border; subcontrol-position: top right; width: 22px; border: none; }
QDoubleSpinBox::down-button, QSpinBox::down-button { subcontrol-origin: border; subcontrol-position: bottom right; width: 22px; border: none; }
QDoubleSpinBox::up-arrow, QSpinBox::up-arrow { image: url(@UP@); width: 9px; height: 9px; }
QDoubleSpinBox::down-arrow, QSpinBox::down-arrow { image: url(@DOWN@); width: 9px; height: 9px; }
QComboBox::drop-down { border: none; width: 26px; }
QComboBox::down-arrow { image: url(@DOWN@); width: 10px; height: 10px; }
QComboBox QAbstractItemView { background: white; border: 1px solid #cfd6e0; selection-background-color: #dbe7ff; selection-color: #1f2937; }
QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus, QLineEdit:focus { border: 1px solid #2563eb; }
QCheckBox { spacing: 8px; background: transparent; }
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #9aa4b2; border-radius: 4px; background: white; }
QCheckBox::indicator:checked { background: #2563eb; border: 1px solid #2563eb; }
QPushButton { background: white; border: 1px solid #cfd6e0; border-radius: 8px; padding: 8px 16px; }
QPushButton:hover { background: #eef3ff; border-color: #93b4f5; }
QPushButton:disabled { color: #b0b7c3; background: #f3f5fa; }
QPushButton#primary { background: #2563eb; color: white; border: none; font-weight: 600; padding: 9px 22px; }
QPushButton#primary:hover { background: #1d4ed8; }
QPushButton#primary:disabled { background: #a9c1f2; color: white; }
QPushButton#danger { background: #fff1f1; color: #b91c1c; border: 1px solid #f3b4b4; font-weight: 600; }
QPushButton#danger:hover { background: #fee2e2; }
QPushButton#danger:disabled { background: #f3f5fa; color: #c7a5a5; border: 1px solid #ecd6d6; }
QProgressBar { border: none; background: #e3e8f2; border-radius: 6px; height: 12px; text-align: center; color: transparent; }
QProgressBar::chunk { background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #3b82f6, stop:1 #2563eb); border-radius: 6px; }
QTableWidget { background: white; alternate-background-color: #f7f9fd; gridline-color: #edf0f6; border: 1px solid #e3e8ef; border-radius: 10px; }
QHeaderView::section { background: #eef2f9; border: none; border-bottom: 1px solid #dfe5ef; padding: 8px; font-weight: 600; color: #374151; }
QTextEdit, QTextBrowser { background: white; border: 1px solid #e3e8ef; border-radius: 10px; padding: 6px; }
QScrollBar:vertical { background: transparent; width: 10px; } QScrollBar::handle:vertical { background: #c9d1de; border-radius: 5px; min-height: 30px; }
QScrollBar:horizontal { background: transparent; height: 10px; } QScrollBar::handle:horizontal { background: #c9d1de; border-radius: 5px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QStatusBar { background: white; color: #4b5563; border-top: 1px solid #e3e8ef; }
QToolTip { background: #111827; color: white; border: none; padding: 6px; }
"""

def build_style():
    """QSS needs image files for spin-box and drop-down arrows: draw them once into the temp folder."""
    d = tempfile.gettempdir(); paths = {}
    for name, pts in (("UP", [(1, 7), (5, 2), (9, 7)]), ("DOWN", [(1, 3), (5, 8), (9, 3)])):
        pm = QtGui.QPixmap(10, 10); pm.fill(QtCore.Qt.transparent); p = QtGui.QPainter(pm); p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setBrush(QtGui.QColor("#4b5563")); p.setPen(QtCore.Qt.NoPen); p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in pts])); p.end()
        path = os.path.join(d, f"tuner_arrow_{name.lower()}.png"); pm.save(path); paths[name] = path.replace("\\", "/")
    return STYLE.replace("@UP@", paths["UP"]).replace("@DOWN@", paths["DOWN"])

def make_icon():
    pm = QtGui.QPixmap(64, 64); pm.fill(QtCore.Qt.transparent); p = QtGui.QPainter(pm); p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setPen(QtCore.Qt.NoPen); p.setBrush(QtGui.QColor("#2563eb")); p.drawRoundedRect(0, 0, 64, 64, 15, 15)
    p.setBrush(QtGui.QColor("white")); p.drawRoundedRect(23, 9, 18, 30, 5, 5)
    p.setBrush(QtGui.QColor("#1e3a8a")); p.drawEllipse(9, 34, 24, 24); p.drawEllipse(31, 34, 24, 24)
    p.setBrush(QtGui.QColor("white")); p.drawEllipse(17, 42, 8, 8); p.drawEllipse(39, 42, 8, 8); p.end()
    return QtGui.QIcon(pm)

def card(layout_cls=QVBoxLayout, name="card"):
    f = QFrame(); f.setObjectName(name); lay = layout_cls(f); lay.setContentsMargins(16, 12, 16, 12); return f, lay

def kpi(title, small=False):
    f, l = card(); l.setSpacing(2); t = QLabel(title); t.setObjectName("kpiTitle"); v = QLabel("-"); v.setObjectName("kpiValue"); sub = QLabel(""); sub.setObjectName("kpiSub")
    if small: v.setStyleSheet("font-size:20px;font-weight:700;")
    sub.setWordWrap(True); [l.addWidget(x) for x in (t, v, sub)]; return f, v, sub

def clear(layout):
    while layout.count():
        it = layout.takeAt(0)
        if it.widget(): it.widget().deleteLater()
        elif it.layout(): clear(it.layout())

def scroll(widget):
    s = QScrollArea(); s.setWidgetResizable(True); s.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff); s.setWidget(widget); s.setFrameShape(QtWidgets.QFrame.NoFrame); return s

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Hybrid Adaptive Tuning Platform  -  simulation-based controller tuning")
        self.resize(1360, 900); self.setStyleSheet(build_style())
        self.job = None; self.last = None; self.exp = None; self.base_cost = None
        self.projects = self._load_projects()
        self.setWindowIcon(make_icon())
        self.tabs = QTabWidget(); self.tabs.setDocumentMode(True)
        central = QWidget(); cl = QVBoxLayout(central); cl.setContentsMargins(0, 0, 0, 0); cl.setSpacing(0)
        cl.addWidget(self._header()); cl.addWidget(self.tabs, 1); self.setCentralWidget(central)
        self._build_project_tab(); self._build_tune_tab(); self._build_results_tab()
        self._build_experiments_tab(); self._build_code_tab(); self._build_real_tab(); self._build_guide_tab()
        self.statusBar().showMessage("Ready. Start on the Project tab, or press Start on the Tune tab to tune the default robot.")
        default = next((i for i, (_, c) in enumerate(self.projects) if c.get("default")), 0)
        self.proj_cb.setCurrentIndex(default); self.load_project(default)

    def _header(self):
        h = QFrame(); h.setObjectName("header"); l = QHBoxLayout(h); l.setContentsMargins(20, 12, 20, 12); l.setSpacing(14)
        logo = QLabel(); logo.setPixmap(make_icon().pixmap(46, 46)); l.addWidget(logo)
        t = QLabel("<div style='font-size:19px;font-weight:700'>Hybrid Adaptive Tuning Platform</div>"
                   "<div style='color:#cfe0ff;font-size:12px'>Simulate in PyBullet &nbsp;&middot;&nbsp; tune with plug-in algorithms &nbsp;&middot;&nbsp; generate Arduino code &nbsp;&middot;&nbsp; verify on the robot</div>")
        l.addWidget(t); l.addStretch(1)
        for i, name in enumerate(["Specify", "Tune", "Review", "Approve", "Test on robot"], 1):
            c = QLabel(f"{i}  {name}"); c.setObjectName("chip"); l.addWidget(c)
        return h

    # ================================================================ projects
    def _load_projects(self):
        out = []
        d = os.path.join(ROOT, "config", "projects")
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".yaml"):
                p = os.path.join(d, fn); out.append((p, yaml.safe_load(open(p)) or {}))
        return out

    def _build_project_tab(self):
        w = QWidget(); lay = QVBoxLayout(w)
        top = QHBoxLayout(); top.addWidget(QLabel("<b>Project:</b>")); self.proj_cb = QComboBox()
        for _, c in self.projects: self.proj_cb.addItem(c.get("title", "?"))
        self.proj_cb.currentIndexChanged.connect(self.load_project); top.addWidget(self.proj_cb, 1)
        b = QPushButton("Save measurements"); b.clicked.connect(self.save_project); top.addWidget(b)
        b = QPushButton("Reset to defaults"); b.clicked.connect(lambda: self.load_project(self.proj_cb.currentIndex(), reset=True)); top.addWidget(b)
        lay.addLayout(top)
        self.proj_desc = QLabel(); self.proj_desc.setWordWrap(True); lay.addWidget(self.proj_desc)
        hero, hl = card(name="hero")
        hl.addWidget(QLabel("<b style='font-size:14px'>Start here</b><br>"
                            "<b>1.</b> Enter your own system's measurements below (grey text under each field says what it means and how to measure it).<br>"
                            "<b>2.</b> Open <b>Tune</b> and press <b>Start tuning</b>. <b>3.</b> Compare tuned and baseline gains in <b>Results</b>. "
                            "<b>4.</b> Generate and approve the Arduino code. <b>5.</b> Test on the robot and load its serial log to close the loop.<br>"
                            "<span style='color:#4b5563'>The simulator is only as good as these numbers: if the real robot behaves differently, correct them here and tune again.</span>"))
        lay.addWidget(hero)
        self.spec_holder = QWidget(); self.spec_lay = QVBoxLayout(self.spec_holder)
        lay.addWidget(scroll(self.spec_holder), 1)
        self.tabs.addTab(w, "1  Project")

    def load_project(self, idx, reset=False):
        if idx < 0: return
        self.proj_path, cfg = self.projects[idx]; self.cfg = cfg
        self.plant_cls = PLANTS[cfg["plant"]]
        self.proj_desc.setText(f"<b>{self.plant_cls.title}.</b> {self.plant_cls.description}")
        clear(self.spec_lay); self.spec_w = {}
        saved = {} if reset else (cfg.get("spec") or {})
        groups = {}
        for f in self.plant_cls.spec_fields:
            if f.group not in groups:
                g = QGroupBox(f.group); groups[f.group] = QFormLayout(g); self.spec_lay.addWidget(g)
            s = spin(f.lo, f.hi, saved.get(f.key, f.default), decimals_for(f), suffix=f.unit, tip=f.help)
            self.spec_w[f.key] = s
            box = QVBoxLayout(); box.addWidget(s); box.addWidget(note(f.help)); groups[f.group].addRow(f.label, box)
        self.spec_lay.addStretch(1)
        self._rebuild_tune_dynamic(); self.guide.setHtml(guide_html(self.plant_cls()))
        has3d = getattr(self.plant_cls, "key", "") == "balancer"
        for b in (self.btn_3d_base, self.btn_3d_tuned): b.setEnabled(has3d)
        self.tabs.setTabEnabled(self.tabs.indexOf(self.code_tab), has3d); self.tabs.setTabEnabled(self.tabs.indexOf(self.real_tab), has3d)
        self.algo_cb.setCurrentText(cfg.get("algorithm", "PSO")); self.budget_sp.setValue(cfg.get("budget", 300))
        self.pop_sp.setValue(cfg.get("population", 12)); self.seed_sp.setValue(cfg.get("seed", 0))
        self.last = None; self.statusBar().showMessage(f"Loaded project: {cfg.get('title')}")

    def save_project(self):
        self.cfg["spec"] = {k: s.value() for k, s in self.spec_w.items()}
        self.cfg.update(algorithm=self.algo_cb.currentText(), budget=self.budget_sp.value(), population=self.pop_sp.value(), seed=self.seed_sp.value())
        yaml.safe_dump(self.cfg, open(self.proj_path, "w"), sort_keys=False)
        self.statusBar().showMessage(f"Saved to {os.path.relpath(self.proj_path, ROOT)}")

    def current_plant(self):
        return self.plant_cls({k: s.value() for k, s in self.spec_w.items()}, {k: s.value() for k, s in self.cw_w.items()})

    def current_bounds(self, plant):
        lo, hi = [], []
        for p in plant.params:
            a, b = self.pb_w[p.key]
            if a.value() >= b.value(): raise ValueError(f"Bounds of {p.label}: minimum must be below maximum.")
            lo.append(a.value()); hi.append(b.value())
        return np.array(lo), np.array(hi)

    # ================================================================ tune tab
    def _build_tune_tab(self):
        w = QWidget(); root = QHBoxLayout(w)
        left = QWidget(); self.tune_lay = QVBoxLayout(left)
        # algorithm
        g = QGroupBox("Search algorithm (plug-in)"); gl = QVBoxLayout(g)
        self.algo_cb = QComboBox(); self.algo_cb.addItems(list(REGISTRY)); gl.addWidget(self.algo_cb)
        self.algo_text = note("", small=False); gl.addWidget(self.algo_text)
        self.hyper_holder = QWidget(); self.hyper_lay = QFormLayout(self.hyper_holder); gl.addWidget(self.hyper_holder)
        self.tune_lay.addWidget(g)
        self.algo_cb.currentTextChanged.connect(self._algo_changed)
        # budget
        g = QGroupBox("Budget and stopping"); f = QFormLayout(g)
        self.budget_sp = ispin(20, 20000, 300, "Number of REAL simulations the search may run."); f.addRow("Budget (real simulations)", self.budget_sp)
        f.addRow("", note("Each simulation takes about 0.1 s. Every algorithm you compare must get the same budget."))
        self.pop_sp = ispin(4, 100, 12, "Candidates per generation."); f.addRow("Population / swarm size", self.pop_sp)
        self.seed_sp = ispin(0, 99999, 0, "Same seed = same result."); f.addRow("Random seed", self.seed_sp)
        self.pat_sp = ispin(0, 5000, 0, "Stop if the best cost has not improved for this many simulations. 0 = off."); f.addRow("Patience (0 = off)", self.pat_sp)
        self.tgt_sp = spin(0, 1e6, 0, 2, 1.0, tip="Stop once the cost is at or below this. 0 = off."); f.addRow("Target cost (0 = off)", self.tgt_sp)
        self.tune_lay.addWidget(g)
        # hybrid helpers
        g = QGroupBox("Hybrid helpers"); gl = QVBoxLayout(g)
        self.sur_cb = QCheckBox("Learned surrogate (skip likely-poor candidates)"); gl.addWidget(self.sur_cb)
        gl.addWidget(note("A Gaussian-process model learns from past simulations. After a warm-up it ranks each batch and only the best half is simulated. "
                          "Skipped candidates get a pessimistic cost. Helpful when simulations are expensive; misleading if the model is poor. Not available for Random Search."))
        self.ada_cb = QCheckBox("Adaptive operator selection (bandit)"); gl.addWidget(self.ada_cb)
        gl.addWidget(note("A UCB1 bandit tries the algorithm's alternative settings (see the Guide tab) and favours whichever recently improved the best cost."))
        self.tune_lay.addWidget(g)
        # dynamic: bounds + weights
        self.dyn_holder = QWidget(); self.dyn_lay = QVBoxLayout(self.dyn_holder); self.dyn_lay.setContentsMargins(0, 0, 0, 0)
        self.tune_lay.addWidget(self.dyn_holder)
        self.tune_lay.addStretch(1)
        root.addWidget(scroll(left), 5)
        # right: live view
        right = QWidget(); rl = QVBoxLayout(right)
        tiles = QHBoxLayout(); tiles.setSpacing(10)
        self.t_state = kpi("STATUS", True); self.t_sims = kpi("REAL SIMULATIONS", True); self.t_best = kpi("BEST COST", True); self.t_base = kpi("BASELINE COST", True)
        for k in (self.t_state, self.t_sims, self.t_best, self.t_base): tiles.addWidget(k[0])
        self.t_state[1].setText("Idle"); rl.addLayout(tiles)
        bar = QHBoxLayout(); self.btn_start = QPushButton("Start tuning"); self.btn_start.setObjectName("primary"); self.btn_start.clicked.connect(self.start_tune)
        self.btn_stop = QPushButton("Stop"); self.btn_stop.setObjectName("danger"); self.btn_stop.setEnabled(False); self.btn_stop.clicked.connect(self.stop_job)
        bar.addWidget(self.btn_start); bar.addWidget(self.btn_stop); bar.addStretch(1); rl.addLayout(bar)
        self.prog = QProgressBar(); rl.addWidget(self.prog)
        self.conv = pg.PlotWidget(title="Best cost so far (lower is better)"); self.conv.setLabel("bottom", "Real simulations used"); self.conv.setLabel("left", "Cost (log scale)")
        self.conv.setLogMode(y=True); self.conv.showGrid(x=True, y=True, alpha=0.25); self.conv.addLegend(); rl.addWidget(self.conv, 3)
        self.tune_log = QTextEdit(); self.tune_log.setReadOnly(True); rl.addWidget(self.tune_log, 1)
        rl.addWidget(note("The dashed line is your baseline (hand-tuned) gains evaluated on the same tests. The curve shows the best cost found so far; the search has to get below the line to be useful."))
        root.addWidget(right, 5)
        self.tabs.addTab(w, "2  Tune")

    def _algo_changed(self, name):
        if name not in REGISTRY: return
        cls = REGISTRY[name]; self.algo_text.setText(f"<b>{cls.summary}.</b> {cls.explanation}")
        clear(self.hyper_lay); self.hyper_w = {}
        for k, sch in cls.param_schema.items():
            if "choices" in sch:
                wdg = QComboBox(); wdg.addItems(sch["choices"]); wdg.setCurrentText(sch["default"])
            elif isinstance(sch["default"], int):
                wdg = ispin(int(sch["min"]), int(sch["max"]), sch["default"], sch["help"])
            else:
                wdg = spin(sch["min"], sch["max"], sch["default"], 3, 0.05, tip=sch["help"])
            self.hyper_w[k] = wdg
            box = QVBoxLayout(); box.addWidget(wdg); box.addWidget(note(sch["help"])); self.hyper_lay.addRow(sch["label"], box)
        self.sur_cb.setEnabled(cls.supports_screening); self.ada_cb.setEnabled(bool(cls.arms))
        if not cls.supports_screening: self.sur_cb.setChecked(False)
        if not cls.arms: self.ada_cb.setChecked(False)

    def _rebuild_tune_dynamic(self):
        clear(self.dyn_lay); plant = self.plant_cls(); self.pb_w, self.cw_w = {}, {}
        g = QGroupBox("Parameters to tune and their safe bounds"); gl = QGridLayout(g)
        gl.addWidget(QLabel("<b>Parameter</b>"), 0, 0); gl.addWidget(QLabel("<b>Min</b>"), 0, 1); gl.addWidget(QLabel("<b>Max</b>"), 0, 2)
        for i, p in enumerate(plant.params):
            r = 1 + 2 * i; lab = QLabel(f"{p.label} <span style='color:#6b7280'>({p.key}, {p.unit})</span>")
            a = spin(-1e6, 1e6, p.lo, 4, (p.hi - p.lo) / 50, tip=p.help); b = spin(-1e6, 1e6, p.hi, 4, (p.hi - p.lo) / 50, tip=p.help)
            self.pb_w[p.key] = (a, b); gl.addWidget(lab, r, 0); gl.addWidget(a, r, 1); gl.addWidget(b, r, 2); gl.addWidget(note(p.help), r + 1, 0, 1, 3)
        self.dyn_lay.addWidget(g)
        g = QGroupBox("Objective: what counts as a good controller (cost weights)"); f = QFormLayout(g)
        for k, (lab, wt, hlp) in plant.cost_terms.items():
            s = spin(0, 1000, wt, 2, 0.5, tip=hlp); self.cw_w[k] = s
            box = QVBoxLayout(); box.addWidget(s); box.addWidget(note(hlp)); f.addRow(lab, box)
        f.addRow("", note("Cost = weighted sum of these terms, averaged over several randomised tests. A fall adds a large penalty (bigger the earlier it falls). Lower is better."))
        self.dyn_lay.addWidget(g)
        self._algo_changed(self.algo_cb.currentText())

    def stop_job(self):
        if self.job: self.job.cancel(); self.statusBar().showMessage("Stopping...")

    def _set_busy(self, busy):
        self.btn_start.setEnabled(not busy); self.btn_stop.setEnabled(busy)
        for b in (self.btn_run_exp, self.btn_gen, self.btn_trace, self.btn_real_overlay): b.setEnabled(not busy)
        self.btn_stop_exp.setEnabled(busy)

    def _run_job(self, fn, on_done, on_progress=None):
        if self.job and self.job.isRunning(): return
        self.job = Job(fn); self._set_busy(True)
        if on_progress: self.job.progress.connect(on_progress)
        def done(r): self._set_busy(False); on_done(r)
        def failed(msg): self._set_busy(False); self.tune_log.append(f"<span style='color:{RED}'>Error:</span><pre>{msg}</pre>"); QMessageBox.critical(self, "Error", msg[-800:])
        self.job.done.connect(done); self.job.failed.connect(failed); self.job.start()

    def start_tune(self):
        try: plant = self.current_plant(); bounds = self.current_bounds(plant)
        except ValueError as e: QMessageBox.warning(self, "Check bounds", str(e)); return
        algo = self.algo_cb.currentText(); pop, budget, seed = self.pop_sp.value(), self.budget_sp.value(), self.seed_sp.value()
        hyper = {k: (w.currentText() if isinstance(w, QComboBox) else w.value()) for k, w in self.hyper_w.items()}
        sur, ada = self.sur_cb.isChecked(), self.ada_cb.isChecked(); pat, tgt = self.pat_sp.value(), self.tgt_sp.value() or None
        self.conv.clear(); self.tune_log.clear(); self.prog.setRange(0, budget); self.prog.setValue(0); self.xs, self.ys = [], []
        self.curve = self.conv.plot([], [], pen=pg.mkPen(BLUE, width=3), name=algo)
        self.t_state[1].setText("Running"); self.t_state[1].setStyleSheet("font-size:20px;font-weight:700;color:#2563eb;")
        self.t_sims[1].setText(f"0 / {budget}"); self.t_best[1].setText("-"); self.t_base[1].setText("..."); self.t_state[2].setText(algo)
        self.tune_log.append(f"<b>{algo}</b> | budget {budget} | population {pop} | seed {seed} | surrogate {'on' if sur else 'off'} | adaptive {'on' if ada else 'off'}")

        def work(job):
            lo, hi = bounds
            base = plant.baseline(); base_cost = plant.evaluate(base); job.progress.emit(("base", base_cost))
            opt = REGISTRY[algo](plant.dim, pop_size=pop, seed=seed, **hyper)
            runner = Runner(plant, opt, bounds, StopRule(budget, pat, target=tgt), use_surrogate=sur, adapt=ada,
                            on_progress=lambda s, b, g, arm, t: job.progress.emit(("step", s, b, g, arm, t)), should_cancel=lambda: job.cancelled)
            res = runner.run()
            if res["best_x"] is None: raise RuntimeError("Stopped before any simulation finished.")
            best = plant.to_dict(lo + res["best_x"] * (hi - lo))
            val = {n: self._validate(plant, p) for n, p in (("baseline", base), ("tuned", best))}
            return dict(res=res, best=best, base=base, base_cost=base_cost, val=val, plant=plant, algo=algo, bounds=(lo, hi),
                        settings=dict(algo=algo, budget=budget, pop=pop, seed=seed, surrogate=sur, adaptive=ada, hyper=hyper))
        self._run_job(work, self._tune_done, self._tune_progress)

    @staticmethod
    def _validate(plant, params):
        sims = [plant.simulate(params, s) for s in plant.valid_seeds]; costs = [plant.cost_of(s) for s in sims]
        return dict(mean=float(np.mean(costs)), std=float(np.std(costs, ddof=1)), falls=int(sum(s["fell"] for s in sims)), n=len(sims))

    def _tune_progress(self, m):
        if m[0] == "base":
            self.base_cost = m[1]; self.t_base[1].setText(f"{m[1]:.1f}"); self.conv.addLine(y=np.log10(max(m[1], 1e-9)), pen=pg.mkPen(GREY, style=QtCore.Qt.DashLine))
            self.tune_log.append(f"Baseline gains cost {m[1]:.2f} on the tuning tests."); return
        _, spent, best, gen, arm, t = m
        self.t_sims[1].setText(f"{spent} / {self.budget_sp.value()}"); self.t_best[1].setText(f"{best:.1f}"); self.t_best[2].setText(f"{t:.0f} s elapsed")
        self.xs.append(spent); self.ys.append(best); self.curve.setData(self.xs, self.ys); self.prog.setValue(spent)
        if gen % 3 == 0 or spent >= self.budget_sp.value():
            arm_txt = ""
            if arm is not None: arm_txt = f" | setting: {REGISTRY[self.algo_cb.currentText()].arms[arm]['label']}"
            self.tune_log.append(f"gen {gen:3d} | sims {spent:4d} | best cost {best:8.2f} | {t:5.1f} s{arm_txt}")

    def _tune_done(self, r):
        self.last = r; res = r["res"]
        self.t_state[1].setText("Finished"); self.t_state[1].setStyleSheet("font-size:20px;font-weight:700;color:#16a34a;"); self.t_state[2].setText(res["reason"])
        self.tune_log.append(f"<b>Finished: {res['reason']}.</b> Real simulations used: {res['spent']}"
                             + (f", candidates screened out by the surrogate: {res['skipped']}" if res["skipped"] else "") + f". Best cost {res['best_f']:.2f}.")
        if res["arm_counts"]:
            self.tune_log.append("Adaptive settings used: " + ", ".join(f"{l} x{int(c)}" for l, c in zip(res["arm_labels"], res["arm_counts"])))
        self._show_results(); self.tabs.setCurrentIndex(2)
        self.statusBar().showMessage("Tuning finished. Compare the tuned and baseline gains on the Results tab.")

    # ================================================================ results tab
    def _build_results_tab(self):
        w = QWidget(); lay = QVBoxLayout(w)
        row = QHBoxLayout(); row.setSpacing(10)
        self.k_alg = kpi("RUN"); self.k_tuned = kpi("TUNED COST (held-out tests)"); self.k_base = kpi("BASELINE COST (held-out tests)"); self.k_gain = kpi("CHANGE IN COST")
        for k in (self.k_alg, self.k_tuned, self.k_base, self.k_gain): row.addWidget(k[0])
        self.k_alg[1].setText("-"); self.k_alg[1].setStyleSheet("font-size:20px;font-weight:700;"); lay.addLayout(row)
        self.res_summary = note("Run a tuning on the Tune tab first. Lower cost is better.", small=False); lay.addWidget(self.res_summary)
        sp = QSplitter(QtCore.Qt.Horizontal)
        self.par_table = QTableWidget(0, 5); self.par_table.setHorizontalHeaderLabels(["Parameter", "Baseline", "Tuned", "Unit", "What it does"])
        self.par_table.horizontalHeader().setStretchLastSection(True); self.par_table.setWordWrap(True); self.par_table.verticalHeader().setVisible(False); self.par_table.setAlternatingRowColors(True); self.par_table.setShowGrid(False)
        sp.addWidget(self.par_table)
        pl = QWidget(); pll = QVBoxLayout(pl)
        bar = QHBoxLayout(); bar.addWidget(QLabel("Test scenario seed:")); self.trace_seed = ispin(0, 99999, 2000, "Held-out scenarios use seeds 2000-2009.")
        bar.addWidget(self.trace_seed); self.btn_trace = QPushButton("Show"); self.btn_trace.clicked.connect(self.show_trace); bar.addWidget(self.btn_trace)
        self.btn_3d_base = QPushButton("Watch baseline in 3D"); self.btn_3d_base.clicked.connect(lambda: self.watch3d("baseline"))
        self.btn_3d_tuned = QPushButton("Watch tuned in 3D"); self.btn_3d_tuned.clicked.connect(lambda: self.watch3d("tuned"))
        bar.addWidget(self.btn_3d_base); bar.addWidget(self.btn_3d_tuned); bar.addStretch(1); pll.addLayout(bar)
        self.tr_main = pg.PlotWidget(title="Tilt angle (deg): the robot is pushed during the test"); self.tr_main.showGrid(x=True, y=True, alpha=0.25); self.tr_main.addLegend()
        self.tr_u = pg.PlotWidget(title="Motor command (PWM)"); self.tr_u.showGrid(x=True, y=True, alpha=0.25); self.tr_u.setXLink(self.tr_main)
        pll.addWidget(self.tr_main, 3); pll.addWidget(self.tr_u, 2); sp.addWidget(pl); sp.setSizes([800, 560]); lay.addWidget(sp, 1)
        lay.addWidget(note("The held-out tests use random conditions the search never saw, so they measure whether the gains generalise rather than being fitted to three scenarios. "
                           "One tuning run is one sample: use the Experiments tab before claiming that an algorithm or helper is better."))
        self.tabs.addTab(w, "3  Results")

    def _show_results(self):
        r = self.last; plant, v = r["plant"], r["val"]
        gain = 100 * (v["baseline"]["mean"] - v["tuned"]["mean"]) / max(v["baseline"]["mean"], 1e-9)
        self.k_alg[1].setText(r["algo"]); self.k_alg[2].setText(f"{r['res']['spent']} real simulations ({r['res']['reason']})")
        self.k_tuned[1].setText(f"{v['tuned']['mean']:.1f}"); self.k_tuned[2].setText(f"{v['tuned']['falls']} falls in {v['tuned']['n']} tests")
        self.k_base[1].setText(f"{v['baseline']['mean']:.1f}"); self.k_base[2].setText(f"{v['baseline']['falls']} falls in {v['baseline']['n']} tests")
        col = GREEN if gain > 0 else RED
        self.k_gain[1].setText(f"{gain:+.0f}%"); self.k_gain[1].setStyleSheet(f"font-size:26px;font-weight:700;color:{col};"); self.k_gain[2].setText("negative = better than baseline" if False else "positive = lower cost than the baseline")
        self.res_summary.setText("This is a <b>single tuning run</b>, so treat the change as an example, not proof that the algorithm is better: use the Experiments tab for evidence.")
        ps = plant.params; self.par_table.setRowCount(len(ps))
        for i, p in enumerate(ps):
            for j, t in enumerate([f"{p.label} ({p.key})", f"{r['base'][p.key]:.4g}", f"{r['best'][p.key]:.4g}", p.unit, p.help]):
                it = QTableWidgetItem(t); it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                if j == 2: it.setForeground(QtGui.QColor(GREEN)); f = it.font(); f.setBold(True); it.setFont(f)
                self.par_table.setItem(i, j, it)
        self.par_table.resizeRowsToContents(); self.par_table.setColumnWidth(0, 175); self.par_table.setColumnWidth(1, 82); self.par_table.setColumnWidth(2, 75); self.par_table.setColumnWidth(3, 105); self.par_table.horizontalHeader().setSectionResizeMode(4, QtWidgets.QHeaderView.Stretch); self.par_table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.trace_seed.setValue(plant.valid_seeds[0]); self.show_trace()

    def show_trace(self):
        if not self.last: return
        r = self.last; plant = r["plant"]; seed = self.trace_seed.value()
        def work(job): return {n: plant.simulate(p, seed, record=True) for n, p in (("baseline", r["base"]), ("tuned", r["best"]))}
        def done(sims):
            self.tr_main.clear(); self.tr_u.clear()
            for n, col in (("baseline", "#9ca3af"), ("tuned", BLUE)):
                s = sims[n]; t = s["trace"]; lab = f"{n}{' (FELL)' if s['fell'] else ''}"
                if t["t"]: self.tr_main.plot(t["t"], t["tilt"], pen=pg.mkPen(col, width=2.5), name=lab); self.tr_u.plot(t["t"], t["u"], pen=pg.mkPen(col, width=1.5))
                elif s["fell"]: self.tr_main.plot([0], [0], name=lab)
        self._run_job(work, done)

    def watch3d(self, which):
        if not self.last: QMessageBox.information(self, "Nothing to show", "Run a tuning first."); return
        r = self.last; params = r["base"] if which == "baseline" else r["best"]
        path = os.path.join(tempfile.gettempdir(), "tuner_replay.json")
        json.dump(dict(plant=r["plant"].key, spec=r["plant"].spec, weights=r["plant"].weights, params=params, seed=self.trace_seed.value()), open(path, "w"))
        subprocess.Popen([sys.executable, os.path.join(ROOT, "gui", "replay3d.py"), path])
        self.statusBar().showMessage(f"Opening the PyBullet 3D window ({which} gains)...")

    # ================================================================ experiments tab
    def _build_experiments_tab(self):
        w = QWidget(); lay = QHBoxLayout(w); left = QWidget(); ll = QVBoxLayout(left)
        ll.addWidget(note("<b>Does the adaptive part really help?</b> Run several algorithms (and variants with the surrogate and the adaptive operator) on the same problem, "
                          "with the same budget and the same seeds, then read the table. The app reports an effect size and a permutation-test p-value against random search "
                          "and says 'cannot tell' when the data cannot support a claim. Few seeds means weak evidence.", small=False))
        g = QGroupBox("Algorithms"); gl = QVBoxLayout(g); self.exp_algo = {}
        for n in REGISTRY:
            c = QCheckBox(n); c.setChecked(True); self.exp_algo[n] = c; gl.addWidget(c)
        ll.addWidget(g)
        g = QGroupBox("Variants"); gl = QVBoxLayout(g)
        self.v_plain = QCheckBox("plain algorithm"); self.v_plain.setChecked(True); self.v_sur = QCheckBox("+ learned surrogate"); self.v_sur.setChecked(True)
        self.v_ada = QCheckBox("+ adaptive operator selection"); [gl.addWidget(c) for c in (self.v_plain, self.v_sur, self.v_ada)]; ll.addWidget(g)
        g = QGroupBox("Protocol (identical for every variant)"); f = QFormLayout(g)
        self.exp_seeds = ispin(2, 100, 5, "Independent runs per variant (seeds 0..n-1)."); f.addRow("Seeds (runs per variant)", self.exp_seeds)
        self.exp_budget = ispin(20, 20000, 200, "Real simulations per run."); f.addRow("Budget (real simulations)", self.exp_budget)
        self.exp_pop = ispin(4, 100, 12, ""); f.addRow("Population size", self.exp_pop)
        self.exp_est = note(""); f.addRow("", self.exp_est); ll.addWidget(g)
        for c in (self.exp_seeds, self.exp_budget): c.valueChanged.connect(self._exp_estimate)
        bar = QHBoxLayout(); self.btn_run_exp = QPushButton("Run experiment"); self.btn_run_exp.setObjectName("primary"); self.btn_run_exp.clicked.connect(self.start_experiment)
        self.btn_stop_exp = QPushButton("Stop"); self.btn_stop_exp.setObjectName("danger"); self.btn_stop_exp.setEnabled(False); self.btn_stop_exp.clicked.connect(self.stop_job)
        bar.addWidget(self.btn_run_exp); bar.addWidget(self.btn_stop_exp); ll.addLayout(bar)
        self.exp_prog = QProgressBar(); ll.addWidget(self.exp_prog); self.exp_msg = note(""); ll.addWidget(self.exp_msg); ll.addStretch(1)
        lay.addWidget(scroll(left), 3)
        right = QWidget(); rl = QVBoxLayout(right)
        self.exp_table = QTableWidget(0, 9); self.exp_table.setHorizontalHeaderLabels(["Variant", "Runs", "Best", "Worst", "Mean", "Std", "Reached target", "Mean sims to target", "Verdict vs Random Search"])
        self.exp_table.horizontalHeader().setStretchLastSection(True); self.exp_table.verticalHeader().setVisible(False); self.exp_table.setAlternatingRowColors(True); self.exp_table.setShowGrid(False); rl.addWidget(self.exp_table, 2)
        self.exp_plot = pg.PlotWidget(title="Mean best cost so far (lower is better)"); self.exp_plot.setLogMode(y=True); self.exp_plot.showGrid(x=True, y=True, alpha=0.25)
        self.exp_plot.setLabel("bottom", "Real simulations used"); self.exp_plot.addLegend(); rl.addWidget(self.exp_plot, 3)
        lay.addWidget(right, 7); self.tabs.addTab(w, "4  Experiments"); self._exp_estimate()

    def _exp_estimate(self):
        n = len(make_variants([a for a, c in self.exp_algo.items() if c.isChecked()], self.v_plain.isChecked(), self.v_sur.isChecked(), self.v_ada.isChecked())) if hasattr(self, "v_ada") else 0
        sec = n * self.exp_seeds.value() * self.exp_budget.value() * 0.12
        self.exp_est.setText(f"{n} variants x {self.exp_seeds.value()} seeds. Estimated time on a typical PC: about {sec / 60:.0f} min (random search is always included as the reference).")

    def start_experiment(self):
        try: plant = self.current_plant(); bounds = self.current_bounds(plant)
        except ValueError as e: QMessageBox.warning(self, "Check bounds", str(e)); return
        algos = [a for a, c in self.exp_algo.items() if c.isChecked()]
        if "Random Search" not in algos: algos.append("Random Search")
        variants = make_variants(algos, self.v_plain.isChecked(), self.v_sur.isChecked(), self.v_ada.isChecked())
        if not any(v["label"] == "Random Search" for v in variants): variants.append(dict(label="Random Search", algo="Random Search", sur=False, adapt=False))
        seeds, budget, pop = list(range(self.exp_seeds.value())), self.exp_budget.value(), self.exp_pop.value()
        self.exp_prog.setRange(0, len(variants) * len(seeds)); self.exp_prog.setValue(0); self.exp_plot.clear()
        def work(job):
            target = 0.5 * plant.evaluate(plant.baseline())
            res = run_experiment(plant, bounds, variants, seeds, budget, pop, progress=lambda d, t, m: job.progress.emit((d, m)), cancel=lambda: job.cancelled)
            rows = summarize(res, budget, target)
            tag = f"experiment_{plant.key}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
            meta = dict(plant=plant.key, spec=plant.spec, weights=plant.weights, budget=budget, pop=pop, seeds=len(seeds), target=target)
            paths = save_experiment(os.path.join(ROOT, "results"), tag, meta, res, rows) if res and not job.cancelled else None
            return dict(res=res, rows=rows, target=target, paths=paths)
        self._run_job(work, self._exp_done, lambda m: (self.exp_prog.setValue(m[0]), self.exp_msg.setText(m[1])))

    def _exp_done(self, r):
        rows = r["rows"]; self.exp_table.setRowCount(len(rows))
        for i, x in enumerate(rows):
            vals = [x["label"], x["runs"], f"{x['best']:.2f}", f"{x['worst']:.2f}", f"{x['mean']:.2f}", f"{x['std']:.2f}", f"{x.get('reached', '-')}/{x['runs']}", f"{x.get('mean_evals_to_target', 0):.0f}", verdict(x)]
            for j, t in enumerate(vals): self.exp_table.setItem(i, j, QTableWidgetItem(str(t)))
        self.exp_table.resizeColumnsToContents(); cols = [BLUE, ORANGE, GREEN, RED, "#7c3aed", "#0891b2", "#ca8a04", GREY, "#be185d", "#4d7c0f"]
        for k, row in enumerate(rows):
            H = [r2["history"] for r2 in r["res"] if r2["label"] == row["label"]]; grid = np.arange(1, row["budget"] + 1)
            curves = [np.interp(grid, [h[0] for h in hh], [h[1] for h in hh], left=np.nan) for hh in H]
            self.exp_plot.plot(grid, np.nanmean(curves, axis=0), pen=pg.mkPen(cols[k % len(cols)], width=2), name=row["label"])
        msg = f"Target for 'reached' = 50% of the baseline cost ({r['target']:.1f})."
        if r["paths"]: msg += f" Raw runs and summary saved to results/{os.path.basename(r['paths'][0])} and .csv"
        self.exp_msg.setText(msg); self.statusBar().showMessage("Experiment finished.")

    # ================================================================ code tab
    def _build_code_tab(self):
        w = self.code_tab = QWidget(); lay = QHBoxLayout(w); left = QWidget(); ll = QVBoxLayout(left)
        ll.addWidget(note("<b>From simulation to your robot.</b> The balancing logic, safety limits and tuned numbers come from a verified template; the app inserts the gains and checks them. "
                          "A language model may write only the hardware part (IMU, motor driver, encoder pins), and its output is rejected automatically if it fails the checks. "
                          "Nothing can be exported until you approve it.", small=False))
        g = QGroupBox("Hardware wiring (Arduino Uno)"); f = QFormLayout(g); self.pin_w = {}
        labels = dict(left_in1="Left motor IN1 (PWM)", left_in2="Left motor IN2 (PWM)", right_in1="Right motor IN1 (PWM)", right_in2="Right motor IN2 (PWM)",
                      encL_a="Left encoder A (interrupt pin 2/3)", encL_b="Left encoder B", encR_a="Right encoder A (interrupt pin 2/3)", encR_b="Right encoder B")
        for k, v in DEFAULT_PINS.items(): self.pin_w[k] = ispin(0, 19, v, "Check against your wiring."); f.addRow(labels[k], self.pin_w[k])
        f.addRow("", note("IMU: MPU6050 on I2C (A4/A5). Defaults are guesses: check them against your own wiring. Uno PWM pins: 3,5,6,9,10,11."))
        ll.addWidget(g)
        g = QGroupBox("Parameters to put in the code"); gl = QVBoxLayout(g); self.code_src = QComboBox(); self.code_src.addItems(["Last tuning result", "Baseline (hand-tuned) gains"]); gl.addWidget(self.code_src); ll.addWidget(g)
        g = QGroupBox("Language model for the hardware block (optional)"); f = QFormLayout(g)
        self.llm_cb = QCheckBox("Use an LLM to write the hardware block"); f.addRow(self.llm_cb)
        self.llm_key = QLineEdit(); self.llm_key.setEchoMode(QLineEdit.Password); self.llm_key.setPlaceholderText("API key (or set ANTHROPIC_API_KEY); never saved"); f.addRow("API key", self.llm_key)
        self.llm_model = QLineEdit("claude-sonnet-5-5"); f.addRow("Model", self.llm_model)
        f.addRow("", note("Off by default: the built-in verified hardware code needs no internet or key. With the LLM on, its output goes through the same checks; if it fails, the built-in code is used instead.")); ll.addWidget(g)
        self.btn_gen = QPushButton("Generate and check code"); self.btn_gen.setObjectName("primary"); self.btn_gen.clicked.connect(self.generate_code); ll.addWidget(self.btn_gen); ll.addStretch(1)
        lay.addWidget(scroll(left), 3)
        right = QWidget(); rl = QVBoxLayout(right)
        self.checks = QTextBrowser(); self.checks.setMaximumHeight(250); rl.addWidget(QLabel("<b>Automatic safety checks</b>")); rl.addWidget(self.checks)
        self.code_view = QTextEdit(); self.code_view.setReadOnly(True); self.code_view.setFont(QtGui.QFont("Consolas", 10)); rl.addWidget(QLabel("<b>Generated sketch (read it before approving)</b>")); rl.addWidget(self.code_view, 1)
        self.approve = QCheckBox("I have read the code and checks, the wiring matches,\nand the robot is on a stand with wheels free for the first test")
        self.approve.stateChanged.connect(self._approve_changed); rl.addWidget(self.approve)
        self.btn_export = QPushButton("Export .ino for the Arduino IDE"); self.btn_export.setEnabled(False); self.btn_export.clicked.connect(self.export_code); rl.addWidget(self.btn_export)
        lay.addWidget(right, 7); self.sketch = None; self.checks_ok = False
        self.tabs.addTab(w, "5  Code and approve")

    def generate_code(self):
        plant = self.current_plant(); use_last = self.code_src.currentIndex() == 0
        if use_last and not self.last: QMessageBox.information(self, "No tuning yet", "Run a tuning first, or choose the baseline gains."); return
        values = self.last["best"] if use_last else plant.baseline(); pins = {k: w.value() for k, w in self.pin_w.items()}
        bounds = {p.key: (self.pb_w[p.key][0].value(), self.pb_w[p.key][1].value()) for p in plant.params}
        meta = dict(robot=self.cfg.get("title", ""), algo=self.last["algo"] if use_last else "baseline", cost=self.last["res"]["best_f"] if use_last else 0, budget=self.last["res"]["spent"] if use_last else 0)
        llm, key, model = self.llm_cb.isChecked(), self.llm_key.text() or os.environ.get("ANTHROPIC_API_KEY", ""), self.llm_model.text()
        def work(job):
            notes = []; hw = offline_hardware_block(pins)
            if llm:
                if not key: notes.append("LLM requested but no API key: used the built-in hardware code.")
                else:
                    try:
                        cand = llm_hardware_block(pins, dict(board="Arduino Uno", imu="MPU6050", driver="dual H-bridge, two PWM pins per motor"), key, model)
                        trial = build_sketch(values, plant.spec, cand, meta); res = run_checks(trial, values, bounds, pins, plant.spec)
                        if all_passed(res): hw = cand; notes.append("Hardware block written by the LLM passed every check.")
                        else: notes.append("LLM output REJECTED (" + "; ".join(n for n, s, _ in res if s == "fail") + "): used the built-in hardware code.")
                    except Exception as e: notes.append(f"LLM call failed ({e}): used the built-in hardware code.")
            sk = build_sketch(values, plant.spec, hw, meta); return sk, run_checks(sk, values, bounds, pins, plant.spec), notes
        def done(r):
            sk, res, notes = r; self.sketch = sk; self.code_view.setPlainText(sk); self.checks_ok = all_passed(res)
            icon = {"pass": f"<span style='color:{GREEN}'>&#10003;</span>", "fail": f"<span style='color:{RED}'>&#10007;</span>", "skip": "<span style='color:#ca8a04'>&ndash;</span>"}
            html = "".join(f"<div>{icon[s]} {n}" + (f" <span style='color:#6b7280'>{d}</span>" if d and s != "pass" else "") + "</div>" for n, s, d in res)
            html += "".join(f"<p><i>{n}</i></p>" for n in notes)
            html += f"<p><b>{'All checks passed.' if self.checks_ok else 'Some checks FAILED: export is blocked.'}</b></p>"
            self.checks.setHtml(html); self.approve.setChecked(False); self._approve_changed()
        self._run_job(work, done)

    def _approve_changed(self):
        self.btn_export.setEnabled(bool(self.sketch) and self.checks_ok and self.approve.isChecked())

    def export_code(self):
        d = QFileDialog.getExistingDirectory(self, "Choose a folder for the sketch")
        if not d: return
        path = export_sketch(self.sketch, d); QMessageBox.information(self, "Exported", f"Saved to:\n{path}\n\nOpen it in the Arduino IDE, press Verify, then Upload with the robot on a stand.")

    # ================================================================ real robot tab
    def _build_real_tab(self):
        w = self.real_tab = QWidget(); lay = QVBoxLayout(w)
        lay.addWidget(note("<b>Close the loop.</b> Log the robot's serial output (Arduino IDE serial monitor, copy the lines into a .csv/.txt file; header lines starting with # are ignored). "
                           "Load it here and compare it with the simulation. Large differences mean the specification is off (mass, centre of mass, motor dead-band, friction): "
                           "correct it on the Project tab and tune again.", small=False))
        bar = QHBoxLayout(); b = QPushButton("Load serial log..."); b.clicked.connect(self.load_log); bar.addWidget(b)
        bar.addWidget(QLabel("Simulated scenario seed:")); self.real_seed = ispin(0, 99999, 2000); bar.addWidget(self.real_seed)
        bar.addWidget(QLabel("Time offset (s):")); self.real_off = spin(-20, 20, 0, 2, 0.1); bar.addWidget(self.real_off)
        self.btn_real_overlay = QPushButton("Overlay simulation"); self.btn_real_overlay.clicked.connect(self.overlay); bar.addWidget(self.btn_real_overlay); bar.addStretch(1); lay.addLayout(bar)
        self.real_pl = pg.PlotWidget(title="Tilt estimate: real robot vs simulation (deg)"); self.real_pl.showGrid(x=True, y=True, alpha=0.25); self.real_pl.addLegend(); lay.addWidget(self.real_pl, 1)
        self.real_msg = QLabel("No log loaded."); self.real_msg.setWordWrap(True); lay.addWidget(self.real_msg); self.real_data = None
        self.tabs.addTab(w, "6  Real robot")

    def load_log(self):
        p, _ = QFileDialog.getOpenFileName(self, "Serial log", "", "Text (*.csv *.txt *.log)")
        if not p: return
        rows = []
        for line in open(p, errors="ignore"):
            if line.startswith("#") or not line.strip(): continue
            try: rows.append([float(x) for x in line.strip().split(",")[:5]])
            except ValueError: continue
        if len(rows) < 5: QMessageBox.warning(self, "Log", "No numeric rows found. Expected: t_ms,angle_deg,gyro_dps,pwm,speed_mps"); return
        a = np.array(rows); self.real_data = dict(t=(a[:, 0] - a[0, 0]) / 1000.0, angle=a[:, 1])
        self.real_pl.clear(); self.real_pl.plot(self.real_data["t"], self.real_data["angle"], pen=pg.mkPen(RED, width=2), name="real robot")
        self.real_msg.setText(f"Loaded {len(a)} samples ({self.real_data['t'][-1]:.1f} s).")

    def overlay(self):
        if not self.real_data: QMessageBox.information(self, "Load a log", "Load a serial log first."); return
        plant = self.current_plant(); params = self.last["best"] if self.last else plant.baseline(); seed = self.real_seed.value()
        def done(sim):
            t = np.array(sim["trace"]["t"]) + self.real_off.value(); y = np.array(sim["trace"]["angle_est"])
            self.real_pl.clear(); self.real_pl.plot(self.real_data["t"], self.real_data["angle"], pen=pg.mkPen(RED, width=2), name="real robot")
            self.real_pl.plot(t, y, pen=pg.mkPen(BLUE, width=2), name="simulation")
            m = (self.real_data["t"] >= t[0]) & (self.real_data["t"] <= t[-1])
            if m.sum() > 3:
                rmse = float(np.sqrt(np.mean((np.interp(self.real_data["t"][m], t, y) - self.real_data["angle"][m]) ** 2)))
                self.real_msg.setText(f"RMS difference over the overlapping {m.sum()} samples: {rmse:.2f} deg. A real push will not match a random simulated push exactly: compare oscillation frequency, damping and size of the recovery, not sample by sample.")
            else: self.real_msg.setText("The time ranges do not overlap: adjust the offset.")
        self._run_job(lambda job: plant.simulate(params, seed, record=True), done)

    # ================================================================ guide tab
    def _build_guide_tab(self):
        self.guide = QTextBrowser(); self.guide.setOpenExternalLinks(True); self.tabs.addTab(self.guide, "Guide")

def main():
    app = QtWidgets.QApplication(sys.argv); w = MainWindow(); w.show(); sys.exit(app.exec())

if __name__ == "__main__": main()
