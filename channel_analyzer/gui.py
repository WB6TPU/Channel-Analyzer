"""PySide6 + pyqtgraph GUI for the channel analyzer."""

from __future__ import annotations

import os
import sys
import traceback

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from . import __version__
from .eye import (
    CTLE,
    CTLE_DEFAULTS,
    METHOD_FOLDED,
    METHOD_STAT,
    NODE_RX,
    NODE_TX,
    EyeOptions,
    EyeResult,
    compute_eye,
)
from .protocols import PROTOCOLS, Protocol
from .simulate import SimResult, Termination, simulate
from .sparams import (
    DEFAULT_PORT_MAP,
    MODE_2PORT,
    MODE_DIFF,
    MODE_SE_N,
    MODE_SE_P,
    PORT_MAPS,
    TwoPort,
    select_channel,
)
from .stimulus import (
    EDGE_DEFS,
    PATTERNS,
    PCIE_PRESETS,
    SHAPES,
    STIM_CLOCK,
    STIM_PATTERN,
    STIM_PULSE,
    STIM_STEP,
    STIMULI,
    StimulusSpec,
    ffe_taps,
    parse_bit_string,
)
from .touchstone import Touchstone, read_touchstone

CUSTOM_PROTOCOL = "Custom"
EQ_NONE = "None"
EQ_DEEMPH = "De-emphasis"
EQ_PRESET = "PCIe preset"
EQ_MANUAL = "Preshoot + de-emphasis"

# Colours matching the reference screenshot
C_RX = "#1f77b4"
C_TX = "#ff7f0e"
C_EMF = "#2ca02c"
BG = "#1b1b1b"


def _dspin(lo, hi, val, step, decimals, suffix="") -> QtWidgets.QDoubleSpinBox:
    w = QtWidgets.QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setValue(val)
    if suffix:
        w.setSuffix(" " + suffix)
    w.setKeyboardTracking(False)
    return w


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Channel Analyzer {__version__}")
        self.resize(1400, 860)
        self.ts: Touchstone | None = None
        self.result: SimResult | None = None
        self._loading_protocol = False

        pg.setConfigOptions(antialias=True, background=BG, foreground="#c8c8c8")

        # ---------------- left: controls ----------------
        controls = QtWidgets.QWidget()
        cl = QtWidgets.QVBoxLayout(controls)
        cl.addWidget(self._build_channel_box())
        cl.addWidget(self._build_protocol_box())
        cl.addWidget(self._build_stimulus_box())
        cl.addWidget(self._build_levels_box())
        cl.addWidget(self._build_eq_box())
        cl.addWidget(self._build_term_box())
        cl.addWidget(self._build_display_box())

        btn_row = QtWidgets.QHBoxLayout()
        self.btn_sim = QtWidgets.QPushButton("Simulate")
        self.btn_sim.setDefault(True)
        self.btn_sim.clicked.connect(self.run_simulation)
        self.chk_auto = QtWidgets.QCheckBox("Auto update")
        self.chk_auto.setChecked(True)
        btn_row.addWidget(self.btn_sim)
        btn_row.addWidget(self.chk_auto)
        cl.addLayout(btn_row)
        cl.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(controls)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(380)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)

        # ---------------- right: plots ----------------
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._build_time_plot(), "Time domain")
        self.tabs.addTab(self._build_sparam_plot(), "Channel response")
        self.tabs.addTab(self._build_eye_tab(), "Eye diagram")
        self.tabs.currentChanged.connect(lambda *_: self.update_eye())
        self.eye: EyeResult | None = None

        split = QtWidgets.QSplitter()
        split.addWidget(scroll)
        split.addWidget(self.tabs)
        split.setStretchFactor(1, 1)
        split.setSizes([400, 1000])
        self.setCentralWidget(split)

        self.status = self.statusBar()
        self._build_menu()

        # debounce timer for auto update
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self.run_simulation)
        self._connect_auto_update()

        self.cmb_protocol.setCurrentText("LVCMOS 2.5 V clock")
        self.apply_protocol()
        self._update_enabled()

    # ======================================================================
    # UI construction
    # ======================================================================
    def _build_menu(self):
        m = self.menuBar().addMenu("&File")
        act_open = m.addAction("&Open Touchstone…")
        act_open.setShortcut(QtGui.QKeySequence.Open)
        act_open.triggered.connect(self.open_file)
        act_csv = m.addAction("&Export waveforms (CSV)…")
        act_csv.triggered.connect(self.export_csv)
        act_png = m.addAction("Export plot (&PNG)…")
        act_png.triggered.connect(self.export_png)
        m.addSeparator()
        m.addAction("E&xit").triggered.connect(self.close)

    def _build_channel_box(self):
        box = QtWidgets.QGroupBox("Channel (Touchstone)")
        f = QtWidgets.QFormLayout(box)
        row = QtWidgets.QHBoxLayout()
        self.btn_open = QtWidgets.QPushButton("Load…")
        self.btn_open.clicked.connect(self.open_file)
        self.lbl_file = QtWidgets.QLabel("No file loaded")
        self.lbl_file.setWordWrap(True)
        row.addWidget(self.btn_open)
        row.addWidget(self.lbl_file, 1)
        f.addRow(row)
        self.cmb_portmap = QtWidgets.QComboBox()
        self.cmb_portmap.addItems(list(PORT_MAPS))
        self.cmb_portmap.setCurrentText(DEFAULT_PORT_MAP)
        f.addRow("4-port mapping", self.cmb_portmap)
        self.cmb_mode = QtWidgets.QComboBox()
        self.cmb_mode.addItems([MODE_DIFF, MODE_SE_P, MODE_SE_N])
        f.addRow("Path", self.cmb_mode)
        self.lbl_finfo = QtWidgets.QLabel("")
        self.lbl_finfo.setWordWrap(True)
        self.lbl_finfo.setStyleSheet("color: gray")
        f.addRow(self.lbl_finfo)
        return box

    def _build_protocol_box(self):
        box = QtWidgets.QGroupBox("Protocol")
        v = QtWidgets.QVBoxLayout(box)
        self.cmb_protocol = QtWidgets.QComboBox()
        self.cmb_protocol.addItems(list(PROTOCOLS) + [CUSTOM_PROTOCOL])
        self.cmb_protocol.currentTextChanged.connect(self.apply_protocol)
        v.addWidget(self.cmb_protocol)
        self.lbl_note = QtWidgets.QLabel("")
        self.lbl_note.setWordWrap(True)
        self.lbl_note.setStyleSheet("color: gray")
        v.addWidget(self.lbl_note)
        self.chk_diff = QtWidgets.QCheckBox("Differential signalling")
        v.addWidget(self.chk_diff)
        return box

    def _build_stimulus_box(self):
        box = QtWidgets.QGroupBox("Drive signal")
        f = QtWidgets.QFormLayout(box)
        self.cmb_stim = QtWidgets.QComboBox()
        self.cmb_stim.addItems(STIMULI)
        f.addRow("Type", self.cmb_stim)
        self.cmb_pattern = QtWidgets.QComboBox()
        self.cmb_pattern.addItems(PATTERNS)
        f.addRow("Pattern", self.cmb_pattern)
        self.txt_bits = QtWidgets.QLineEdit("0101100111")
        self.txt_bits.setPlaceholderText("e.g. 0011010111 or 0xA5")
        f.addRow("Custom bits", self.txt_bits)
        self.spn_nbits = QtWidgets.QSpinBox()
        self.spn_nbits.setRange(1, 200_000)
        self.spn_nbits.setValue(127)
        self.spn_nbits.setKeyboardTracking(False)
        self.lbl_nbits = QtWidgets.QLabel("Bits")
        f.addRow(self.lbl_nbits, self.spn_nbits)
        self.spn_rate = _dspin(0.001, 200.0, 2.5, 0.1, 4, "Gb/s")
        f.addRow("Data rate", self.spn_rate)
        self.spn_clk = _dspin(0.001, 50_000.0, 100.0, 10.0, 3, "MHz")
        f.addRow("Clock frequency", self.spn_clk)
        self.spn_pulse = _dspin(0.05, 1000.0, 1.0, 0.5, 2, "UI")
        f.addRow("Pulse width", self.spn_pulse)
        self.spn_rj = _dspin(0.0, 10_000.0, 0.0, 0.1, 3, "ps rms")
        self.spn_rj.setToolTip("Random jitter added to every TX edge (also used by the statistical eye).")
        f.addRow("TX random jitter", self.spn_rj)
        self.cmb_stim.currentTextChanged.connect(self._update_enabled)
        self.cmb_pattern.currentTextChanged.connect(self._update_enabled)
        return box

    def _build_levels_box(self):
        box = QtWidgets.QGroupBox("Levels and edges (at TX pad into nominal load)")
        f = QtWidgets.QFormLayout(box)
        self.spn_vlow = _dspin(-20, 20, 0.0, 0.05, 4, "V")
        self.spn_vhigh = _dspin(-20, 20, 1.0, 0.05, 4, "V")
        self.lbl_vlow = QtWidgets.QLabel("Low level")
        self.lbl_vhigh = QtWidgets.QLabel("High level")
        f.addRow(self.lbl_vlow, self.spn_vlow)
        f.addRow(self.lbl_vhigh, self.spn_vhigh)
        self.spn_vcm = _dspin(-20, 20, 1.2, 0.05, 3, "V")
        f.addRow("Common mode", self.spn_vcm)
        self.spn_edge = _dspin(0.0, 100_000.0, 100.0, 5.0, 2, "ps")
        f.addRow("Edge time", self.spn_edge)
        self.cmb_edgedef = QtWidgets.QComboBox()
        self.cmb_edgedef.addItems(EDGE_DEFS)
        f.addRow("Edge definition", self.cmb_edgedef)
        self.cmb_shape = QtWidgets.QComboBox()
        self.cmb_shape.addItems(SHAPES)
        f.addRow("Edge shaping", self.cmb_shape)
        return box

    def _build_eq_box(self):
        box = QtWidgets.QGroupBox("TX equalization")
        f = QtWidgets.QFormLayout(box)
        self.cmb_eq = QtWidgets.QComboBox()
        self.cmb_eq.addItems([EQ_NONE, EQ_DEEMPH, EQ_PRESET, EQ_MANUAL])
        f.addRow("Mode", self.cmb_eq)
        self.spn_deemph = _dspin(-20, 0, -3.5, 0.5, 2, "dB")
        f.addRow("De-emphasis", self.spn_deemph)
        self.spn_preshoot = _dspin(0, 10, 0.0, 0.5, 2, "dB")
        f.addRow("Preshoot", self.spn_preshoot)
        self.cmb_preset = QtWidgets.QComboBox()
        self.cmb_preset.addItems([f"{k}  ({p:g} / {d:g} dB)" for k, (p, d) in PCIE_PRESETS.items()])
        self.cmb_preset.setCurrentIndex(4)
        f.addRow("Preset", self.cmb_preset)
        self.lbl_taps = QtWidgets.QLabel("")
        self.lbl_taps.setStyleSheet("color: gray")
        f.addRow(self.lbl_taps)
        self.cmb_eq.currentTextChanged.connect(self._update_enabled)
        return box

    def _build_term_box(self):
        box = QtWidgets.QGroupBox("Source / load")
        f = QtWidgets.QFormLayout(box)
        self.spn_zs = _dspin(0.01, 1e7, 50.0, 1.0, 2, "Ω")
        self.spn_rl = _dspin(0.01, 1e9, 1e6, 1.0, 2, "Ω")
        self.spn_cl = _dspin(0.0, 1e6, 0.0, 0.5, 3, "pF")
        self.lbl_zs = QtWidgets.QLabel("Source impedance")
        self.lbl_rl = QtWidgets.QLabel("Load resistance")
        f.addRow(self.lbl_zs, self.spn_zs)
        f.addRow(self.lbl_rl, self.spn_rl)
        f.addRow("Load capacitance", self.spn_cl)
        return box

    def _build_display_box(self):
        box = QtWidgets.QGroupBox("Display")
        g = QtWidgets.QGridLayout(box)
        self.chk_rx = QtWidgets.QCheckBox("RX")
        self.chk_tx = QtWidgets.QCheckBox("TX pad")
        self.chk_emf = QtWidgets.QCheckBox("Source EMF")
        for c in (self.chk_rx, self.chk_tx, self.chk_emf):
            c.setChecked(True)
        self.chk_legs = QtWidgets.QCheckBox("Show P/N legs (differential)")
        g.addWidget(self.chk_rx, 0, 0)
        g.addWidget(self.chk_tx, 0, 1)
        g.addWidget(self.chk_emf, 0, 2)
        g.addWidget(self.chk_legs, 1, 0, 1, 3)
        for c in (self.chk_rx, self.chk_tx, self.chk_emf, self.chk_legs):
            c.toggled.connect(self.redraw)
        return box

    def _build_time_plot(self):
        self.pw = pg.PlotWidget()
        self.pw.showGrid(x=True, y=True, alpha=0.25)
        self.pw.setLabel("bottom", "Time", units="s")
        self.pw.setLabel("left", "Voltage", units="V")
        self.legend = self.pw.addLegend(offset=(-10, 10), brush=pg.mkBrush(27, 27, 27, 200))
        return self.pw

    def _build_sparam_plot(self):
        w = pg.GraphicsLayoutWidget()
        self.p_il = w.addPlot(row=0, col=0)
        self.p_il.showGrid(x=True, y=True, alpha=0.25)
        self.p_il.setLabel("left", "Magnitude", units="dB")
        self.p_il.setLabel("bottom", "Frequency", units="Hz")
        self.p_il.addLegend(offset=(-10, 10))
        return w

    # ======================================================================
    # behaviour
    # ======================================================================
    def _connect_auto_update(self):
        widgets = [
            self.cmb_portmap, self.cmb_mode, self.chk_diff, self.cmb_stim, self.cmb_pattern, self.txt_bits,
            self.spn_nbits, self.spn_rate, self.spn_clk, self.spn_pulse, self.spn_rj, self.spn_vlow, self.spn_vhigh,
            self.spn_vcm, self.spn_edge, self.cmb_edgedef, self.cmb_shape, self.cmb_eq, self.spn_deemph,
            self.spn_preshoot, self.cmb_preset, self.spn_zs, self.spn_rl, self.spn_cl,
        ]
        for w in widgets:
            if isinstance(w, QtWidgets.QComboBox):
                w.currentIndexChanged.connect(self._changed)
            elif isinstance(w, QtWidgets.QCheckBox):
                w.toggled.connect(self._changed)
            elif isinstance(w, QtWidgets.QLineEdit):
                w.editingFinished.connect(self._changed)
            else:
                w.valueChanged.connect(self._changed)
        self.cmb_portmap.currentIndexChanged.connect(self._plot_sparams)
        self.cmb_mode.currentIndexChanged.connect(self._plot_sparams)
        self.chk_diff.toggled.connect(self._update_enabled)

    def _changed(self, *_):
        if self._loading_protocol:
            return
        self._update_taps_label()
        if self.chk_auto.isChecked() and self.ts is not None:
            self._timer.start()

    def _update_enabled(self, *_):
        kind = self.cmb_stim.currentText()
        is_pat = kind == STIM_PATTERN
        custom = is_pat and self.cmb_pattern.currentText() == "Custom"
        self.cmb_pattern.setEnabled(is_pat)
        self.txt_bits.setEnabled(custom)
        self.spn_nbits.setEnabled(not custom and kind != STIM_PULSE)
        self.lbl_nbits.setText({STIM_CLOCK: "Half-cycles", STIM_STEP: "Length (UI)"}.get(kind, "Bits"))
        self.spn_rate.setEnabled(kind != STIM_CLOCK)
        self.spn_clk.setEnabled(kind == STIM_CLOCK)
        self.spn_pulse.setEnabled(kind == STIM_PULSE)
        eq = self.cmb_eq.currentText()
        data = kind in (STIM_PATTERN, STIM_PULSE, STIM_STEP)
        self.cmb_eq.setEnabled(data)
        self.spn_deemph.setEnabled(data and eq in (EQ_DEEMPH, EQ_MANUAL))
        self.spn_preshoot.setEnabled(data and eq == EQ_MANUAL)
        self.cmb_preset.setEnabled(data and eq == EQ_PRESET)
        diff = self.chk_diff.isChecked()
        self.spn_vcm.setEnabled(diff)
        self.chk_legs.setEnabled(diff)
        self.lbl_vlow.setText("Low level (diff)" if diff else "Low level")
        self.lbl_vhigh.setText("High level (diff)" if diff else "High level")
        self.lbl_zs.setText("Source impedance (diff)" if diff else "Source impedance")
        self.lbl_rl.setText("Load resistance (diff)" if diff else "Load resistance")
        self._update_taps_label()

    def _ffe(self):
        eq = self.cmb_eq.currentText()
        if eq == EQ_NONE:
            return None
        if eq == EQ_DEEMPH:
            return ffe_taps(0.0, self.spn_deemph.value())
        if eq == EQ_MANUAL:
            return ffe_taps(self.spn_preshoot.value(), self.spn_deemph.value())
        key = self.cmb_preset.currentText().split()[0]
        return ffe_taps(*PCIE_PRESETS[key])

    def _update_taps_label(self):
        taps = self._ffe()
        if taps is None:
            self.lbl_taps.setText("")
        else:
            self.lbl_taps.setText("Taps c-1, c0, c+1 = " + ", ".join(f"{c:+.3f}" for c in taps))

    def apply_protocol(self, *_):
        name = self.cmb_protocol.currentText()
        p: Protocol | None = PROTOCOLS.get(name)
        if p is None:
            self.lbl_note.setText("Custom: set every parameter by hand.")
            return
        self._loading_protocol = True
        try:
            self.lbl_note.setText(p.note)
            self.chk_diff.setChecked(p.differential)
            self.cmb_stim.setCurrentText(p.default_stimulus)
            if p.bit_rate:
                self.spn_rate.setValue(p.bit_rate / 1e9)
            self.spn_clk.setValue(p.clock_freq / 1e6)
            self.spn_vlow.setValue(p.v_low)
            self.spn_vhigh.setValue(p.v_high)
            self.spn_vcm.setValue(p.v_cm)
            self.spn_edge.setValue(p.edge_time * 1e12)
            self.cmb_edgedef.setCurrentText(p.edge_def)
            self.cmb_shape.setCurrentText(p.shape)
            self.spn_zs.setValue(p.z_source)
            self.spn_rl.setValue(p.r_load)
            self.spn_cl.setValue(p.c_load * 1e12)
            self.spn_nbits.setValue(8 if p.default_stimulus == STIM_CLOCK else 127)
            self.cmb_eq.setCurrentText(EQ_NONE)
            if p.deemph_db:
                self.spn_deemph.setValue(p.deemph_db)
            if self.ts is not None and self.ts.nports == 4:
                self.cmb_mode.setCurrentText(MODE_DIFF if p.differential else MODE_SE_P)
            c = CTLE_DEFAULTS.get(p.name)
            nyq = (p.bit_rate or 2 * p.clock_freq) / 2
            c = c or CTLE(-6.0, nyq / 4, nyq * 2)
            self.spn_adc.setValue(c.adc_db)
            self.spn_fp1.setValue(c.fp1 / 1e9)
            self.spn_fp2.setValue(c.fp2 / 1e9)
            self.chk_ctle.setChecked(False)
            self.chk_dfe.setChecked(False)
        finally:
            self._loading_protocol = False
        self._update_enabled()
        self._changed()

    # ---------------------------------------------------------------- file
    def open_file(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open Touchstone file", "", "Touchstone (*.s*p *.ts);;All files (*)"
        )
        if path:
            self.load_file(path)

    def load_file(self, path: str):
        try:
            self.ts = read_touchstone(path)
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Could not read file", str(e))
            return
        n = self.ts.nports
        self.lbl_file.setText(os.path.basename(path))
        self.lbl_finfo.setText(self.ts.summary())
        four = n == 4
        self.cmb_portmap.setEnabled(four)
        self.cmb_mode.blockSignals(True)
        self.cmb_mode.clear()
        if four:
            self.cmb_mode.addItems([MODE_DIFF, MODE_SE_P, MODE_SE_N])
            self.cmb_mode.setCurrentText(MODE_DIFF if self.chk_diff.isChecked() else MODE_SE_P)
        else:
            self.cmb_mode.addItem(MODE_2PORT)
        self.cmb_mode.blockSignals(False)
        self.cmb_mode.setEnabled(four)
        self._plot_sparams()
        self.run_simulation()

    def _channel(self) -> TwoPort:
        mode = self.cmb_mode.currentText() if self.ts.nports == 4 else MODE_2PORT
        return select_channel(self.ts, mode, self.cmb_portmap.currentText())

    def _plot_sparams(self, *_):
        self.p_il.clear()
        if self.ts is None:
            return
        try:
            tp = self._channel()
        except Exception as e:  # noqa: BLE001
            self.status.showMessage(str(e))
            return
        f = tp.freq
        db = lambda x: 20 * np.log10(np.maximum(np.abs(x), 1e-12))  # noqa: E731
        lab = tp.label
        lab11 = lab[:-2] + lab[-1] * 2  # e.g. S31 -> S11, SDD21 -> SDD11
        self.p_il.plot(f, db(tp.s[:, 1, 0]), pen=pg.mkPen(C_RX, width=2), name=f"{lab} (insertion)")
        self.p_il.plot(f, db(tp.s[:, 0, 0]), pen=pg.mkPen(C_TX, width=1.5), name=f"{lab11} (return)")
        self.p_il.setTitle(f"Reference impedance {tp.z0:g} Ω")

    # ---------------------------------------------------------------- simulate
    def _spec(self) -> StimulusSpec:
        kind = self.cmb_stim.currentText()
        if kind == STIM_PATTERN and self.cmb_pattern.currentText() == "Custom":
            parse_bit_string(self.txt_bits.text())  # validate early
        return StimulusSpec(
            kind=kind,
            bit_rate=self.spn_rate.value() * 1e9,
            clock_freq=self.spn_clk.value() * 1e6,
            pattern=self.cmb_pattern.currentText(),
            custom_bits=self.txt_bits.text(),
            nbits=self.spn_nbits.value(),
            pulse_ui=self.spn_pulse.value(),
            v_low=self.spn_vlow.value(),
            v_high=self.spn_vhigh.value(),
            edge_time=self.spn_edge.value() * 1e-12,
            edge_def=self.cmb_edgedef.currentText(),
            shape=self.cmb_shape.currentText(),
            ffe=self._ffe() if kind != STIM_CLOCK else None,
            rj_rms=self.spn_rj.value() * 1e-12,
        )

    def run_simulation(self):
        if self.ts is None:
            self.status.showMessage("Load a Touchstone file first.")
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            tp = self._channel()
            term = Termination(self.spn_zs.value(), self.spn_rl.value(), self.spn_cl.value() * 1e-12)
            diff = self.chk_diff.isChecked()
            if diff and self.ts.nports == 4 and self.cmb_mode.currentText() != MODE_DIFF:
                self.status.showMessage("Note: differential protocol on a single-ended path.")
            self.result = simulate(tp, self._spec(), term, diff, v_cm=self.spn_vcm.value())
            r = self.result
            msg = (f"{tp.label}, Z0 = {tp.z0:g} Ω | UI = {r.ui * 1e12:.4g} ps | "
                   f"channel delay ≈ {r.delay * 1e9:.4g} ns | dt = {r.dt * 1e12:.3g} ps | {len(r.t):,} points")
            if r.warnings:
                msg += " | ⚠ " + " ".join(r.warnings)
            self.status.showMessage(msg)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.status.showMessage(f"Error: {e}")
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.redraw()
        self.update_eye()

    def redraw(self, *_):
        self.pw.clear()
        self.legend.clear()
        r = self.result
        if r is None:
            return
        t = r.t
        traces = [("rx", "RX", C_RX, self.chk_rx), ("tx", "TX pad", C_TX, self.chk_tx),
                  ("emf", "Source EMF", C_EMF, self.chk_emf)]
        legs = r.differential and self.chk_legs.isChecked()
        for key, name, color, chk in traces:
            if not chk.isChecked():
                continue
            if legs:
                p, n = r.legs(key)
                self.pw.plot(t, p, pen=pg.mkPen(color, width=2), name=f"{name} P")
                self.pw.plot(t, n, pen=pg.mkPen(color, width=2, style=QtCore.Qt.DashLine), name=f"{name} N")
            else:
                label = f"{name} (diff)" if r.differential else name
                self.pw.plot(t, getattr(r, key), pen=pg.mkPen(color, width=2), name=label)
        self.pw.enableAutoRange()


    # ======================================================================
    # eye diagram
    # ======================================================================
    def _build_eye_tab(self):
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)

        panel = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(panel)
        self.cmb_eye_method = QtWidgets.QComboBox()
        self.cmb_eye_method.addItems([METHOD_FOLDED, METHOD_STAT])
        f.addRow("Method", self.cmb_eye_method)
        self.cmb_eye_disp = QtWidgets.QComboBox()
        self.cmb_eye_disp.addItems(["Density", "Traces"])
        f.addRow("Display", self.cmb_eye_disp)
        self.cmb_eye_node = QtWidgets.QComboBox()
        self.cmb_eye_node.addItems([NODE_RX, NODE_TX])
        f.addRow("Node", self.cmb_eye_node)
        self.cmb_ber = QtWidgets.QComboBox()
        self.cmb_ber.addItems([f"1e-{k}" for k in range(3, 16)])
        self.cmb_ber.setCurrentText("1e-12")
        f.addRow("BER target", self.cmb_ber)
        self.spn_noise = _dspin(0.0, 10_000.0, 0.0, 0.5, 2, "mV rms")
        f.addRow("RX noise", self.spn_noise)

        f.addRow(QtWidgets.QLabel("<b>RX equalization</b>"))
        self.chk_ctle = QtWidgets.QCheckBox("CTLE (PCIe reference form)")
        f.addRow(self.chk_ctle)
        self.spn_adc = _dspin(-30.0, 0.0, -9.0, 1.0, 1, "dB")
        f.addRow("DC gain (ADC)", self.spn_adc)
        self.spn_fp1 = _dspin(0.001, 500.0, 2.0, 0.5, 3, "GHz")
        f.addRow("Pole 1", self.spn_fp1)
        self.spn_fp2 = _dspin(0.001, 500.0, 8.0, 0.5, 3, "GHz")
        f.addRow("Pole 2", self.spn_fp2)
        self.chk_dfe = QtWidgets.QCheckBox("1-tap DFE")
        f.addRow(self.chk_dfe)
        self.chk_dfe_auto = QtWidgets.QCheckBox("Auto tap (first post-cursor)")
        self.chk_dfe_auto.setChecked(True)
        f.addRow(self.chk_dfe_auto)
        self.spn_dfe = _dspin(-5000.0, 5000.0, 0.0, 1.0, 2, "mV")
        f.addRow("Tap d1", self.spn_dfe)

        f.addRow(QtWidgets.QLabel("<b>Measurements</b>"))
        self.tbl_meas = QtWidgets.QTableWidget(0, 2)
        self.tbl_meas.horizontalHeader().setVisible(False)
        self.tbl_meas.verticalHeader().setVisible(False)
        self.tbl_meas.horizontalHeader().setStretchLastSection(True)
        self.tbl_meas.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.tbl_meas.setMinimumHeight(230)
        f.addRow(self.tbl_meas)
        self.lbl_eye_notes = QtWidgets.QLabel("")
        self.lbl_eye_notes.setWordWrap(True)
        self.lbl_eye_notes.setStyleSheet("color: #e0b050")
        f.addRow(self.lbl_eye_notes)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(390)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)

        self.pw_eye = pg.PlotWidget()
        self.pw_eye.showGrid(x=True, y=True, alpha=0.25)
        self.pw_eye.setLabel("bottom", "Time", units="s")
        self.pw_eye.setLabel("left", "Voltage", units="V")
        self.eye_img = pg.ImageItem(axisOrder="col-major")
        self.eye_img.setColorMap(pg.colormap.get("inferno"))
        self.pw_eye.addItem(self.eye_img)
        self.eye_iso = pg.IsocurveItem(pen=pg.mkPen("#4fc3f7", width=2), axisOrder="col-major")
        self.eye_iso.setParentItem(self.eye_img)
        self.eye_traces = pg.PlotDataItem(connect="finite", pen=pg.mkPen((31, 119, 180, 60), width=1))
        self.pw_eye.addItem(self.eye_traces)

        h.addWidget(scroll)
        h.addWidget(self.pw_eye, 1)

        for wdg in (self.cmb_eye_method, self.cmb_eye_disp, self.cmb_eye_node, self.cmb_ber):
            wdg.currentIndexChanged.connect(self._eye_changed)
        for wdg in (self.spn_noise, self.spn_adc, self.spn_fp1, self.spn_fp2, self.spn_dfe):
            wdg.valueChanged.connect(self._eye_changed)
        for wdg in (self.chk_ctle, self.chk_dfe, self.chk_dfe_auto):
            wdg.toggled.connect(self._eye_changed)
        self._eye_enable()
        return w

    def _eye_enable(self):
        rx = self.cmb_eye_node.currentText() == NODE_RX
        ctle = self.chk_ctle.isChecked() and rx
        for wdg in (self.spn_adc, self.spn_fp1, self.spn_fp2):
            wdg.setEnabled(ctle)
        self.chk_ctle.setEnabled(rx)
        self.chk_dfe.setEnabled(rx)
        dfe = self.chk_dfe.isChecked() and rx
        self.chk_dfe_auto.setEnabled(dfe)
        self.spn_dfe.setEnabled(dfe and not self.chk_dfe_auto.isChecked())
        self.cmb_eye_disp.setEnabled(self.cmb_eye_method.currentText() == METHOD_FOLDED)

    def _eye_changed(self, *_):
        self._eye_enable()
        self.update_eye()

    def _eye_options(self) -> EyeOptions:
        ctle = None
        if self.chk_ctle.isChecked():
            ctle = CTLE(self.spn_adc.value(), self.spn_fp1.value() * 1e9, self.spn_fp2.value() * 1e9)
        return EyeOptions(
            method=self.cmb_eye_method.currentText(),
            node=self.cmb_eye_node.currentText(),
            ctle=ctle,
            dfe=self.chk_dfe.isChecked(),
            dfe_tap=None if self.chk_dfe_auto.isChecked() else self.spn_dfe.value() * 1e-3,
            noise_rms=self.spn_noise.value() * 1e-3,
            rj_rms=self.spn_rj.value() * 1e-12,
            ber=float(self.cmb_ber.currentText()),
        )

    def update_eye(self):
        if self.tabs.currentIndex() != 2 or self.result is None:
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            self.eye = compute_eye(self.result, self._eye_options())
        except Exception as e:  # noqa: BLE001
            self.eye = None
            self.eye_img.clear()
            self.eye_iso.setData(None)
            self.eye_traces.setData([], [])
            self.tbl_meas.setRowCount(0)
            self.lbl_eye_notes.setText(str(e))
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        ey = self.eye
        if ey.dfe_tap and self.chk_dfe_auto.isChecked():
            self.spn_dfe.blockSignals(True)
            self.spn_dfe.setValue(ey.dfe_tap * 1e3)
            self.spn_dfe.blockSignals(False)

        traces = ey.method == METHOD_FOLDED and self.cmb_eye_disp.currentText() == "Traces"
        dx = ey.x[1] - ey.x[0]
        dv = ey.v[1] - ey.v[0]
        rect = QtCore.QRectF(ey.x[0] - dx / 2, ey.v[0] - dv / 2, dx * len(ey.x), dv * len(ey.v))
        if traces:
            self.eye_img.clear()
            xx, vv = ey.traces[0]
            self.eye_traces.setData(xx, vv)
        else:
            self.eye_traces.setData([], [])
            d = ey.density / max(ey.density.max(), 1e-300)
            img = np.log10(np.maximum(d, 1e-9)) if ey.method == METHOD_STAT else np.log1p(200 * d)
            self.eye_img.setImage(img, autoLevels=True)
            self.eye_img.setRect(rect)
        if ey.ber_map is not None:
            self.eye_iso.setData(np.log10(ey.ber_map), level=np.log10(self._eye_options().ber))
        else:
            self.eye_iso.setData(None)
        self.pw_eye.setTitle(f"{ey.method} eye, {self.cmb_eye_node.currentText()}, UI = {ey.ui * 1e12:.4g} ps"
                             + ("   (cyan = BER contour)" if ey.ber_map is not None else ""))
        self.pw_eye.setXRange(ey.x[0], ey.x[-1], padding=0)
        self.pw_eye.setYRange(ey.v[0], ey.v[-1], padding=0.02)

        self.tbl_meas.setRowCount(len(ey.measurements))
        for i, (k, v) in enumerate(ey.measurements.items()):
            self.tbl_meas.setItem(i, 0, QtWidgets.QTableWidgetItem(k))
            self.tbl_meas.setItem(i, 1, QtWidgets.QTableWidgetItem(v))
        self.tbl_meas.resizeColumnToContents(0)
        self.lbl_eye_notes.setText("\n".join(ey.notes))

    # ---------------------------------------------------------------- export
    def export_csv(self):
        if self.result is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export waveforms", "waveforms.csv", "CSV (*.csv)")
        if not path:
            return
        r = self.result
        np.savetxt(path, np.column_stack([r.t, r.emf, r.tx, r.rx]), delimiter=",",
                   header="time_s,source_emf_V,tx_pad_V,rx_V", comments="")
        self.status.showMessage(f"Saved {path}")

    def export_png(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export plot", "plot.png", "PNG (*.png)")
        if path:
            self.tabs.currentWidget().grab().save(path)
            self.status.showMessage(f"Saved {path}")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    app = QtWidgets.QApplication(argv)
    apply_dark_theme(app)
    win = MainWindow()
    if len(argv) > 1 and os.path.isfile(argv[1]):
        win.load_file(argv[1])
    win.show()
    return app.exec()


def apply_dark_theme(app: QtWidgets.QApplication) -> None:
    app.setStyle("Fusion")
    pal = QtGui.QPalette()
    for role, col in [
        (QtGui.QPalette.Window, "#2b2b2b"), (QtGui.QPalette.WindowText, "#dddddd"),
        (QtGui.QPalette.Base, "#1e1e1e"), (QtGui.QPalette.AlternateBase, "#2b2b2b"),
        (QtGui.QPalette.Text, "#dddddd"), (QtGui.QPalette.Button, "#353535"),
        (QtGui.QPalette.ButtonText, "#dddddd"), (QtGui.QPalette.Highlight, "#2a82da"),
        (QtGui.QPalette.HighlightedText, "#ffffff"), (QtGui.QPalette.ToolTipBase, "#2b2b2b"),
        (QtGui.QPalette.ToolTipText, "#dddddd"),
    ]:
        pal.setColor(role, QtGui.QColor(col))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Text, QtGui.QColor("#6a6a6a"))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.ButtonText, QtGui.QColor("#6a6a6a"))
    app.setPalette(pal)
