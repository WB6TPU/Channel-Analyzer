"""Generate synthetic Touchstone files for trying out the app.

    python tools/make_sample_channels.py [output_dir]

Creates:
  pcb_trace_10cm.s2p      – 10 cm, 50 Ω microstrip-like line with 45 Ω via/connector stubs at each end
  diff_channel_25cm.s4p   – 25 cm differential pair (two 50 Ω lines, weak coupling), ports 1→3 / 2→4
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from channel_analyzer.touchstone import write_touchstone  # noqa: E402

C0 = 299_792_458.0


def line_abcd(f, length, z0, er_eff=3.6, k_skin=4.0, k_diel=4.0):
    """ABCD of a lossy line. Loss in dB/m = k_skin·sqrt(f/GHz) + k_diel·(f/GHz)."""
    fg = f / 1e9
    alpha = (k_skin * np.sqrt(fg) + k_diel * fg) / 8.686  # Np/m
    beta = 2 * np.pi * f * np.sqrt(er_eff) / C0
    gl = (alpha + 1j * beta) * length
    a = np.cosh(gl)
    b = z0 * np.sinh(gl)
    c = np.sinh(gl) / z0
    d = a
    return np.stack([np.stack([a, b], -1), np.stack([c, d], -1)], -2)


def abcd_to_s(m, z0=50.0):
    a, b, c, d = m[:, 0, 0], m[:, 0, 1], m[:, 1, 0], m[:, 1, 1]
    den = a + b / z0 + c * z0 + d
    s11 = (a + b / z0 - c * z0 - d) / den
    s12 = 2 * (a * d - b * c) / den
    s21 = 2 / den
    s22 = (-a + b / z0 - c * z0 + d) / den
    return np.stack([np.stack([s11, s12], -1), np.stack([s21, s22], -1)], -2)


def cascade(*ms):
    out = ms[0]
    for m in ms[1:]:
        out = out @ m
    return out


def single_line(f, length, z_line=50.0, z_stub=45.0, stub_len=0.008):
    return abcd_to_s(
        cascade(
            line_abcd(f, stub_len, z_stub),
            line_abcd(f, length, z_line),
            line_abcd(f, stub_len, z_stub),
        )
    )


def main(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    f = np.arange(1, 4001) * 10e6  # 10 MHz … 40 GHz

    s2 = single_line(f, 0.10, z_line=50.0)
    write_touchstone(os.path.join(out_dir, "pcb_trace_10cm.s2p"), f, s2, 50.0,
                     "Synthetic 10 cm 50-ohm trace with 45-ohm via/connector sections (8 mm) at each end")

    # Differential pair: P line 1->3, N line 2->4, small symmetric coupling
    sp = single_line(f, 0.25, z_line=50.0)
    sn = single_line(f, 0.25, z_line=50.0)
    s4 = np.zeros((len(f), 4, 4), dtype=complex)
    for (i, j), s in (((0, 2), sp), ((1, 3), sn)):
        s4[:, i, i] = s[:, 0, 0]
        s4[:, i, j] = s[:, 0, 1]
        s4[:, j, i] = s[:, 1, 0]
        s4[:, j, j] = s[:, 1, 1]
    k = 0.03  # weak near/far-end coupling
    for a, b in ((0, 1), (2, 3)):
        s4[:, a, b] = s4[:, b, a] = k * (s4[:, 0, 0] + 0.02)
    for a, b in ((0, 3), (1, 2)):
        s4[:, a, b] = s4[:, b, a] = k * s4[:, 2, 0]
    write_touchstone(os.path.join(out_dir, "diff_channel_25cm.s4p"), f, s4, 50.0,
                     "Synthetic 25 cm differential pair, single-ended ports, P: 1->3, N: 2->4")
    print("wrote samples to", out_dir)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "examples"))
