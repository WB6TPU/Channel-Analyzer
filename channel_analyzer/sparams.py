"""Reduce a Touchstone network to the 2-port channel that is simulated.

A channel used by the simulator is a :class:`TwoPort`: a 2x2 S-matrix vs.
frequency with a single real reference impedance.  For differential signalling
on a 4-port file this is the differential-mode block SDD of the mixed-mode
S-matrix (reference impedance 2*Z0).  For a single-ended signal it is the
through path of one line, with the other ports terminated in Z0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .touchstone import Touchstone

# Named 4-port port maps: (p_in, n_in, p_out, n_out), 1-based.
PORT_MAPS: dict[str, tuple[int, int, int, int]] = {
    "1→3, 2→4  (in: 1,2  out: 3,4)": (1, 2, 3, 4),
    "1→2, 3→4  (in: 1,3  out: 2,4)": (1, 3, 2, 4),
}
DEFAULT_PORT_MAP = "1→3, 2→4  (in: 1,2  out: 3,4)"

MODE_DIFF = "Differential (SDD21)"
MODE_SE_P = "Single-ended, line P"
MODE_SE_N = "Single-ended, line N"
MODE_2PORT = "2-port as given"


@dataclass
class TwoPort:
    freq: np.ndarray  # (F,) Hz
    s: np.ndarray  # (F, 2, 2)
    z0: float  # reference impedance, ohms
    label: str = ""

    @property
    def s21(self) -> np.ndarray:
        return self.s[:, 1, 0]


def mixed_mode(s4: np.ndarray, ports: tuple[int, int, int, int]) -> np.ndarray:
    """Convert a single-ended 4-port to mixed-mode.

    Returns Smm (F,4,4) ordered [D1, D2, C1, C2] where port 1 is the input pair
    and port 2 the output pair, i.e. Smm[:, :2, :2] = [[SDD11, SDD12], [SDD21, SDD22]].
    """
    idx = [p - 1 for p in ports]  # p_in, n_in, p_out, n_out
    s = s4[:, idx][:, :, idx]
    r = 1 / np.sqrt(2)
    m = r * np.array(
        [
            [1, -1, 0, 0],  # D1 = (p_in - n_in)/√2
            [0, 0, 1, -1],  # D2
            [1, 1, 0, 0],  # C1
            [0, 0, 1, 1],  # C2
        ],
        dtype=float,
    )
    return m @ s @ m.T  # m is orthogonal -> inverse = transpose


def select_channel(ts: Touchstone, mode: str, port_map: str = DEFAULT_PORT_MAP) -> TwoPort:
    """Extract the 2-port to simulate from a Touchstone file."""
    n = ts.nports
    z0 = float(ts.z0[0])
    if not np.allclose(ts.z0, z0):
        raise ValueError("Files with different reference impedances per port are not supported.")

    if n == 2:
        return TwoPort(ts.freq, ts.s.copy(), z0, label="S21")
    if n != 4:
        raise ValueError(f"{n}-port files are not supported yet (use a 2-port or 4-port file).")

    ports = PORT_MAPS[port_map]
    if mode == MODE_DIFF:
        smm = mixed_mode(ts.s, ports)
        return TwoPort(ts.freq, smm[:, :2, :2].copy(), 2 * z0, label="SDD21")
    if mode in (MODE_SE_P, MODE_SE_N):
        p_in, n_in, p_out, n_out = ports
        a, b = (p_in, p_out) if mode == MODE_SE_P else (n_in, n_out)
        idx = [a - 1, b - 1]
        s = ts.s[:, idx][:, :, idx].copy()
        return TwoPort(ts.freq, s, z0, label=f"S{b}{a}")
    raise ValueError(f"Unknown channel mode {mode!r}")


def interpolate_to_grid(tp: TwoPort, f_grid: np.ndarray, taper_frac: float = 0.1) -> np.ndarray:
    """Interpolate S(f) onto ``f_grid`` (which starts at 0 Hz).

    * DC: if the file has no DC point, the DC value is extrapolated from the
      real part of the lowest frequency point (phase forced to 0).
    * Interpolation is on magnitude and unwrapped phase, which tracks long
      delays better than real/imag interpolation.
    * Above the last file frequency all terms are forced to zero; the top
      ``taper_frac`` of the file band is rolled off with a raised cosine to
      avoid Gibbs ringing from the abrupt band edge.
    """
    f = tp.freq
    s = tp.s
    if f[0] > 0:
        s_dc = np.real(s[0])[None, :, :].astype(complex)
        f = np.concatenate([[0.0], f])
        s = np.concatenate([s_dc, s], axis=0)

    out = np.zeros((len(f_grid), 2, 2), dtype=complex)
    fmax = f[-1]
    in_band = f_grid <= fmax
    fg = f_grid[in_band]
    for i in range(2):
        for j in range(2):
            mag = np.abs(s[:, i, j])
            ph = np.unwrap(np.angle(s[:, i, j]))
            out[in_band, i, j] = np.interp(fg, f, mag) * np.exp(1j * np.interp(fg, f, ph))

    if taper_frac > 0:
        f0 = fmax * (1 - taper_frac)
        w = np.ones_like(f_grid)
        t = (f_grid - f0) / (fmax - f0)
        roll = (f_grid > f0) & in_band
        w[roll] = 0.5 * (1 + np.cos(np.pi * t[roll]))
        w[~in_band] = 0.0
        out *= w[:, None, None]
    return out
