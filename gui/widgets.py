import traceback
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Signal

class Job(QtCore.QThread):
    """Runs a function off the GUI thread. fn(job) may call job.progress.emit(...) and check job.cancelled."""
    progress = Signal(object); done = Signal(object); failed = Signal(str)
    def __init__(self, fn):
        super().__init__(); self.fn = fn; self.cancelled = False
    def cancel(self): self.cancelled = True
    def run(self):
        try: self.done.emit(self.fn(self))
        except Exception: self.failed.emit(traceback.format_exc())

def spin(lo, hi, value, decimals=4, step=None, suffix="", tip=""):
    s = QtWidgets.QDoubleSpinBox(); s.setDecimals(decimals); s.setRange(lo, hi); s.setValue(value)
    s.setSingleStep(step or (hi - lo) / 100); s.setSuffix(f" {suffix}" if suffix else ""); s.setToolTip(tip)
    s.setKeyboardTracking(False); s.setMaximumWidth(230); return s

def ispin(lo, hi, value, tip=""):
    s = QtWidgets.QSpinBox(); s.setRange(lo, hi); s.setValue(value); s.setToolTip(tip); s.setMaximumWidth(230); return s

def note(text, small=True):
    l = QtWidgets.QLabel(text); l.setWordWrap(True)
    l.setStyleSheet("color:#5a6472;" + ("font-size:11px;" if small else "")); return l

def decimals_for(f):
    m = max(abs(f.default), abs(f.hi)); return 6 if m < 0.01 else 4 if m < 1 else 3 if m < 100 else 1
