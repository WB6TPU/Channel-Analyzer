"""Linear time-domain simulation of source → channel → load.

Circuit (single-ended or differential mode, all in the channel's reference Z0):

    Vs (EMF) ──[Zs]── port 1 ═══ channel (2-port S) ═══ port 2 ──[ZL = RL ‖ CL]── gnd
                      (TX pad)                           (RX)

With Γs = (Zs-Z0)/(Zs+Z0), ΓL = (ZL-Z0)/(ZL+Z0) and the incident wave
a = Vs·Z0/(Zs+Z0):
    Γin  = S11 + S12·S21·ΓL / (1 - S22·ΓL)
    V1+  = a / (1 - Γs·Γin)            V_tx = V1+ · (1 + Γin)
    V2-  = S21·V1+ / (1 - S22·ΓL)      V_rx = V2- · (1 + ΓL)
These transfer functions include all multiple reflections.  They are turned
into impulse responses with an inverse real FFT and convolved with the EMF.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import fftconvolve

from .sparams import TwoPort, interpolate_to_grid
from .stimulus import Stimulus, StimulusSpec, build_stimulus


@dataclass
class Termination:
    z_source: float  # ohms (real)
    r_load: float  # ohms
    c_load: float = 0.0  # farads, in parallel with r_load

    def zl(self, f: np.ndarray) -> np.ndarray:
        w = 2 * np.pi * f
        return self.r_load / (1 + 1j * w * self.r_load * self.c_load)


@dataclass
class SimSettings:
    dt: float | None = None  # time step; None = automatic
    max_impulse_len: float | None = None  # s; None = from file frequency step
    max_points: int = 2**22


@dataclass
class SimResult:
    """Everything needed to plot waveforms now and eye diagrams later."""

    t: np.ndarray  # s
    emf: np.ndarray  # V, source EMF
    tx: np.ndarray  # V, TX pad
    rx: np.ndarray  # V, receiver
    ui: float  # unit interval, s
    t0: float  # first bit boundary at the source, s
    bits: np.ndarray
    delay: float  # estimated channel delay (TX → RX), s
    differential: bool
    v_cm: float = 0.0
    dt: float = 0.0
    warnings: list[str] = field(default_factory=list)
    h_rx: np.ndarray | None = None  # impulse response EMF→RX (for eye / pulse-response work)
    f: np.ndarray | None = None  # frequency grid used
    H_rx: np.ndarray | None = None  # transfer function EMF→RX
    H_tx: np.ndarray | None = None  # transfer function EMF→TX
    h_tx: np.ndarray | None = None  # impulse response EMF→TX
    spec: StimulusSpec | None = None  # stimulus actually simulated
    emf_scale: float = 1.0  # EMF = level-at-pad × emf_scale

    def legs(self, which: str) -> tuple[np.ndarray, np.ndarray]:
        """P/N single-ended legs for a differential result (ideal common mode)."""
        v = {"emf": self.emf, "tx": self.tx, "rx": self.rx}[which]
        return self.v_cm + v / 2, self.v_cm - v / 2


def transfer_functions(tp_s: np.ndarray, z0: float, f: np.ndarray, term: Termination):
    """Return (H_tx, H_rx) = (V_tx/Vs, V_rx/Vs) on grid f, given S on that grid."""
    s11, s12, s21, s22 = tp_s[:, 0, 0], tp_s[:, 0, 1], tp_s[:, 1, 0], tp_s[:, 1, 1]
    zs = term.z_source
    zl = term.zl(f)
    gs = (zs - z0) / (zs + z0)
    gl = (zl - z0) / (zl + z0)
    a = z0 / (zs + z0)
    gin = s11 + s12 * s21 * gl / (1 - s22 * gl)
    v1p = a / (1 - gs * gin)
    h_tx = v1p * (1 + gin)
    h_rx = s21 * v1p / (1 - s22 * gl) * (1 + gl)
    return h_tx, h_rx


def emf_scale(term: Termination) -> float:
    """Factor that converts a 'level at the pad into the nominal load' to EMF (DC)."""
    return (term.z_source + term.r_load) / term.r_load


def auto_dt(spec: StimulusSpec, fmax_file: float) -> float:
    ui = 1 / (2 * spec.clock_freq) if spec.kind == "Clock" else 1 / spec.bit_rate
    dt = min(ui / 64, spec.edge_time / 20 if spec.edge_time > 0 else ui / 128)
    # never finer than needed: ~20 samples per period at the top of the file band
    dt = max(dt, 1 / (40 * fmax_file))
    return dt


def simulate(
    tp: TwoPort,
    spec: StimulusSpec,
    term: Termination,
    differential: bool,
    v_cm: float = 0.0,
    settings: SimSettings | None = None,
) -> SimResult:
    settings = settings or SimSettings()
    warnings: list[str] = []
    fmax_file = tp.freq[-1]

    dt = settings.dt or auto_dt(spec, fmax_file)
    ui_est = 1 / (2 * spec.clock_freq) if spec.kind == "Clock" else 1 / spec.bit_rate
    n_bits_est = len(spec.custom_bits) if (spec.kind == "Bit pattern" and spec.pattern == "Custom") else spec.nbits
    rec_est = (spec.lead_ui + n_bits_est + spec.pulse_ui + 8) * ui_est
    if rec_est / dt > settings.max_points:
        dt = rec_est / settings.max_points
        warnings.append(f"Time step increased to {dt * 1e12:.3g} ps to keep the record under {settings.max_points:,} points.")
    if 1 / (2 * dt) > fmax_file * 1.0001:
        nyq_note = (
            f"Simulation bandwidth ({1 / (2 * dt) / 1e9:.3g} GHz) exceeds the file's last frequency "
            f"({fmax_file / 1e9:.3g} GHz); the channel response is set to zero above it."
        )
        if spec.edge_time > 0 and 0.35 / spec.edge_time > fmax_file:
            warnings.append(nyq_note + " The stimulus edge is faster than the file bandwidth supports.")

    # Impulse-response length: the file's frequency step sets the time span it can resolve.
    df_file = float(np.min(np.diff(tp.freq))) if len(tp.freq) > 1 else fmax_file
    t_imp = settings.max_impulse_len or 1.0 / df_file
    n_imp = int(2 ** np.ceil(np.log2(max(t_imp / dt, 64))))
    if n_imp > settings.max_points:
        n_imp = settings.max_points
        warnings.append(
            f"Impulse response truncated to {n_imp * dt * 1e9:.3g} ns (point limit); "
            "very long reflections may be cut."
        )

    f = np.fft.rfftfreq(n_imp, dt)
    s_grid = interpolate_to_grid(tp, f)
    h_tx_f, h_rx_f = transfer_functions(s_grid, tp.z0, f, term)
    h_tx = np.fft.irfft(h_tx_f, n_imp)
    h_rx = np.fft.irfft(h_rx_f, n_imp)

    # Channel delay estimate from the impulse-response peaks
    k_tx = int(np.argmax(np.abs(h_tx[: n_imp // 2])))
    k_rx = int(np.argmax(np.abs(h_rx[: n_imp // 2])))
    delay = max(0, k_rx - k_tx) * dt

    # Give the RX waveform time to settle after the last bit.
    spec_run = StimulusSpec(**{**spec.__dict__})
    spec_run.tail_time = spec.tail_time + 2 * delay + 1 * (
        1 / (2 * spec.clock_freq) if spec.kind == "Clock" else 1 / spec.bit_rate
    )
    stim: Stimulus = build_stimulus(spec_run, dt)
    scale = emf_scale(term)
    emf = stim.v * scale

    # Remove the initial DC value before convolving so the record starts settled.
    v0 = emf[0]
    x = emf - v0
    n = len(x)
    tx = fftconvolve(x, h_tx)[:n] + v0 * np.real(h_tx_f[0])
    rx = fftconvolve(x, h_rx)[:n] + v0 * np.real(h_rx_f[0])

    return SimResult(
        t=stim.t,
        emf=emf,
        tx=tx,
        rx=rx,
        ui=stim.ui,
        t0=stim.t0,
        bits=stim.bits,
        delay=delay,
        differential=differential,
        v_cm=v_cm,
        dt=dt,
        warnings=warnings,
        h_rx=h_rx,
        h_tx=h_tx,
        spec=spec_run,
        emf_scale=scale,
        f=f,
        H_rx=h_rx_f,
        H_tx=h_tx_f,
    )
