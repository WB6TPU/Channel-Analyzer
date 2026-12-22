"""Drive-signal (source EMF) generation.

The waveform is built as a sum of shaped edges:
    v(t) = level[0] + Σ_k (level[k] - level[k-1]) · e(t - t_k)
where e(t) is a unit edge (0 → 1) whose 50 % point is at t = 0 and whose
10–90 % or 20–80 % time equals the requested edge time.  This handles NRZ,
clocks, pulses, steps and multi-level (FFE / de-emphasis) symbols uniformly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq
from scipy.special import erf, erfinv

# --------------------------------------------------------------------------
# PRBS
# --------------------------------------------------------------------------

# ITU-T O.150 / OIF polynomials:  x^n + x^m + 1  -> (n, m)
PRBS_POLY: dict[str, tuple[int, int]] = {
    "PRBS7": (7, 6),
    "PRBS9": (9, 5),
    "PRBS11": (11, 9),
    "PRBS15": (15, 14),
    "PRBS23": (23, 18),
    "PRBS31": (31, 28),
}


def prbs(name: str, nbits: int, seed: int | None = None) -> np.ndarray:
    """Return ``nbits`` bits (uint8) of the named PRBS (Fibonacci LFSR).

    The full period is 2^n - 1; if ``nbits`` exceeds it the sequence repeats.
    ``seed`` is the initial non-zero register state (default all ones).
    """
    n, m = PRBS_POLY[name]
    mask = (1 << n) - 1
    state = (seed if seed else mask) & mask
    if state == 0:
        raise ValueError("PRBS seed must be non-zero")
    out = np.empty(nbits, dtype=np.uint8)
    for i in range(nbits):
        bit = ((state >> (n - 1)) ^ (state >> (m - 1))) & 1
        state = ((state << 1) | bit) & mask
        out[i] = bit
    return out


def parse_bit_string(text: str) -> np.ndarray:
    """Parse a user bit string. Accepts 0/1 with optional spaces, '_' or commas.
    A '0x' prefix means hexadecimal (MSB first)."""
    t = text.strip().replace(" ", "").replace("_", "").replace(",", "")
    if not t:
        raise ValueError("The custom bit string is empty.")
    if t.lower().startswith("0x"):
        h = t[2:]
        bits = "".join(f"{int(c, 16):04b}" for c in h)
        return np.array([int(c) for c in bits], dtype=np.uint8)
    if set(t) - {"0", "1"}:
        raise ValueError("The custom bit string may only contain 0 and 1 (or use 0x… for hex).")
    return np.array([int(c) for c in t], dtype=np.uint8)


# --------------------------------------------------------------------------
# Edge shapes
# --------------------------------------------------------------------------

SHAPES = ("Raised cosine", "Gaussian", "Linear ramp", "None (ideal)")
EDGE_DEFS = ("20%-80%", "10%-90%")


def _edge_fraction(edge_def: str) -> tuple[float, float]:
    return (0.2, 0.8) if edge_def.startswith("20") else (0.1, 0.9)


def unit_edge(shape: str, edge_time: float, edge_def: str):
    """Return (func, half_span): func(t) gives the 0→1 edge centred at t=0;
    half_span is the time beyond which the edge is fully settled."""
    lo, hi = _edge_fraction(edge_def)
    if shape.startswith("None") or edge_time <= 0:
        return (lambda t: (t >= 0).astype(float)), 0.0

    if shape == "Linear ramp":
        full = edge_time / (hi - lo)  # 0-100 % duration

        def f(t):
            return np.clip(t / full + 0.5, 0.0, 1.0)

        return f, full / 2

    if shape == "Raised cosine":
        # e(x) = 0.5(1 - cos(pi x)), x in [0, 1] over the full duration T
        x_lo = np.arccos(1 - 2 * lo) / np.pi
        x_hi = np.arccos(1 - 2 * hi) / np.pi
        full = edge_time / (x_hi - x_lo)

        def f(t):
            x = np.clip(t / full + 0.5, 0.0, 1.0)
            return 0.5 * (1 - np.cos(np.pi * x))

        return f, full / 2

    if shape == "Gaussian":
        # Step response of a Gaussian filter = normal CDF
        k = np.sqrt(2) * (erfinv(2 * hi - 1) - erfinv(2 * lo - 1))
        sigma = edge_time / k

        def f(t):
            return 0.5 * (1 + erf(t / (np.sqrt(2) * sigma)))

        return f, 4.5 * sigma

    raise ValueError(f"Unknown edge shape {shape!r}")


def measure_edge_time(t: np.ndarray, v: np.ndarray, lo: float, hi: float) -> float:
    """Measure the lo–hi rise time of a monotonic 0→1 waveform (for tests)."""
    t_lo = brentq(lambda x: np.interp(x, t, v) - lo, t[0], t[-1])
    t_hi = brentq(lambda x: np.interp(x, t, v) - hi, t[0], t[-1])
    return t_hi - t_lo


# --------------------------------------------------------------------------
# TX FFE (de-emphasis / PCIe presets)
# --------------------------------------------------------------------------

# PCIe Gen3/4/5 presets: (preshoot dB, de-emphasis dB)
PCIE_PRESETS: dict[str, tuple[float, float]] = {
    "P0": (0.0, -6.0),
    "P1": (0.0, -3.5),
    "P2": (0.0, -4.4),
    "P3": (0.0, -2.5),
    "P4": (0.0, 0.0),
    "P5": (1.9, 0.0),
    "P6": (2.5, 0.0),
    "P7": (3.5, -6.0),
    "P8": (3.5, -3.5),
    "P9": (3.5, 0.0),
    "P10": (0.0, -9.5),
}


def ffe_taps(preshoot_db: float, deemph_db: float) -> tuple[float, float, float]:
    """3-tap FFE (c-1, c0, c+1) for a preshoot / de-emphasis pair.

    Uses the PCIe definitions with |c-1| + c0 + |c+1| = 1 (full swing):
        de-emphasis = 20 log10(V_steady / V_transition_bit)  (≤ 0 dB)
        preshoot    = 20 log10(V_pre_bit / V_steady)          (≥ 0 dB)
    """
    p = 10 ** (preshoot_db / 20)
    d = 10 ** (-abs(deemph_db) / 20)
    s = 1.0 / (p + 1.0 / d - 1.0)  # steady-state level
    b = (1 - p * s) / 2  # |c+1|
    a = (1 - s / d) / 2  # |c-1|
    c0 = 1 - a - b
    return -a, c0, -b


def apply_ffe(symbols: np.ndarray, taps: tuple[float, float, float]) -> np.ndarray:
    """Apply FFE to ±1 symbols. y_k = c-1·x_{k+1} + c0·x_k + c+1·x_{k-1}.
    The first/last symbols are extended (repeated) at the edges."""
    cm1, c0, cp1 = taps
    x = np.concatenate([[symbols[0]], symbols, [symbols[-1]]])
    return cm1 * x[2:] + c0 * x[1:-1] + cp1 * x[:-2]


# --------------------------------------------------------------------------
# Stimulus assembly
# --------------------------------------------------------------------------

STIM_PULSE = "Single pulse"
STIM_STEP = "Step"
STIM_CLOCK = "Clock"
STIM_PATTERN = "Bit pattern"
STIMULI = (STIM_PULSE, STIM_STEP, STIM_CLOCK, STIM_PATTERN)
PATTERNS = tuple(PRBS_POLY) + ("Custom",)


@dataclass
class StimulusSpec:
    kind: str = STIM_PATTERN
    bit_rate: float = 2.5e9  # b/s (data stimuli)
    clock_freq: float = 100e6  # Hz (clock stimulus)
    pattern: str = "PRBS7"
    custom_bits: str = "0101100111"
    nbits: int = 127
    pulse_ui: float = 1.0  # single-pulse width in UI
    v_low: float = 0.0  # level for bit 0, at the pad into the nominal load
    v_high: float = 1.0  # level for bit 1
    edge_time: float = 100e-12
    edge_def: str = "20%-80%"
    shape: str = "Raised cosine"
    ffe: tuple[float, float, float] | None = None  # (c-1, c0, c+1) or None
    lead_ui: float = 1.0  # idle UIs before the first bit
    tail_time: float = 0.0  # extra idle time after the last bit (s)
    rj_rms: float = 0.0  # TX random jitter (rms, s) applied to every edge time
    rj_seed: int = 1


@dataclass
class Stimulus:
    t: np.ndarray  # time axis, s
    v: np.ndarray  # waveform (at nominal-load reference; scale to EMF later)
    ui: float  # unit interval, s
    t0: float  # time of the first bit boundary
    bits: np.ndarray  # the bit sequence that was driven
    levels: np.ndarray = field(default_factory=lambda: np.zeros(0))  # per-UI target levels


def build_bits(spec: StimulusSpec) -> tuple[np.ndarray, float]:
    """Return (bits, ui) for the stimulus kind."""
    if spec.kind == STIM_CLOCK:
        ui = 1.0 / (2.0 * spec.clock_freq)
        ncyc = max(1, spec.nbits // 2)
        bits = np.tile(np.array([1, 0], dtype=np.uint8), ncyc)
        return bits, ui

    ui = 1.0 / spec.bit_rate
    if spec.kind == STIM_STEP:
        return np.ones(max(1, spec.nbits), dtype=np.uint8), ui
    if spec.kind == STIM_PULSE:
        return np.array([1], dtype=np.uint8), ui
    if spec.pattern == "Custom":
        return parse_bit_string(spec.custom_bits), ui
    return prbs(spec.pattern, spec.nbits), ui


def build_stimulus(spec: StimulusSpec, dt: float) -> Stimulus:
    """Sample the stimulus on a uniform grid with step ``dt``."""
    bits, ui = build_bits(spec)
    edge, half_span = unit_edge(spec.shape, spec.edge_time, spec.edge_def)

    if spec.kind == STIM_PULSE:
        # one pulse of width pulse_ui·UI, framed by idle zeros
        times = np.array([0.0, spec.pulse_ui * ui])
        sym = np.array([1.0, -1.0])  # ±1 symbols: idle(-1) -> 1 -> -1
        sym_levels = np.array([-1.0, 1.0, -1.0])
        n_ui_total = spec.pulse_ui + 2.0
    else:
        sym = 2.0 * bits.astype(float) - 1.0
        if spec.ffe is not None and spec.kind != STIM_CLOCK:
            # Idle line before the pattern is a long run of '0' -> pad with -1
            pad = np.concatenate([[-1.0, -1.0], sym])
            sym = apply_ffe(pad, spec.ffe)[2:]
            idle = apply_ffe(np.array([-1.0, -1.0, -1.0]), spec.ffe)[1]
        else:
            idle = -1.0
        sym_levels = np.concatenate([[idle], sym])
        times = np.arange(len(sym)) * ui
        n_ui_total = len(sym)

    t0 = spec.lead_ui * ui
    t_end = t0 + n_ui_total * ui + spec.tail_time + half_span
    n = int(np.ceil(t_end / dt)) + 1
    t = np.arange(n) * dt

    # map ±1 symbol levels to volts (FFE levels scale between v_low and v_high)
    mid = 0.5 * (spec.v_high + spec.v_low)
    amp = 0.5 * (spec.v_high - spec.v_low)
    lv = mid + amp * sym_levels

    # Ideal staircase (hard steps at edge centres) ...
    t_edges = t0 + times
    if spec.rj_rms > 0 and len(t_edges) > 0:
        rng = np.random.default_rng(spec.rj_seed)
        jit = np.clip(rng.normal(0.0, spec.rj_rms, len(t_edges)), -0.45 * ui, 0.45 * ui)
        t_edges = t_edges + jit
    idx = np.searchsorted(t_edges, t, side="right")
    v = lv[idx].astype(float)
    # ... plus a local correction (shaped edge minus hard step) around each edge.
    steps = np.diff(lv)
    if half_span > 0:
        span = int(np.ceil(half_span / dt)) + 2
        for k in np.nonzero(steps)[0]:
            tk = t_edges[k]
            ic = int(round(tk / dt))
            i0 = max(ic - span, 0)
            i1 = min(n, ic + span + 1)
            tt = t[i0:i1] - tk
            v[i0:i1] += steps[k] * (edge(tt) - (tt >= 0))
    return Stimulus(t=t, v=v, ui=ui, t0=t0, bits=bits, levels=lv)
