"""Protocol presets. See protocol_research.md for sources and which values are estimates.

Amplitudes are defined at the transmitter pad into the nominal load (the
datasheet/spec convention).  The simulator converts them to a source EMF using
the source and load impedances.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Protocol:
    name: str
    differential: bool
    bit_rate: float  # b/s; 0 for clock-only protocols
    clock_freq: float  # Hz default for clock stimulus
    v_low: float  # level for '0' (diff: differential voltage; SE: single-ended)
    v_high: float  # level for '1'
    v_cm: float  # common-mode (diff) used for P/N leg display
    edge_time: float  # s
    edge_def: str
    shape: str
    z_source: float  # ohms (diff for differential protocols)
    r_load: float  # ohms (diff for differential protocols)
    c_load: float  # F (across the load)
    default_stimulus: str
    deemph_db: float = 0.0  # Gen1/2 de-emphasis default (applied only if enabled)
    supports_presets: bool = False
    note: str = ""


_HIZ = 1e6

PROTOCOLS: dict[str, Protocol] = {
    p.name: p
    for p in [
        Protocol(
            "LVDS", True, 400e6, 200e6, -0.350, 0.350, 1.2, 500e-12, "20%-80%", "Raised cosine",
            100.0, 100.0, 0.0, "Bit pattern",
            note="TIA/EIA-644: |VOD| 247–454 mV (350 typ), VOS 1.125–1.375 V, tr/tf 400–600 ps 20-80 (SN65LVDS31). "
            "Real LVDS drivers are current-mode (high source Z); 100 Ω here gives a back-terminated equivalent.",
        ),
        Protocol(
            "PCIe Gen1 (2.5 GT/s)", True, 2.5e9, 1.25e9, -0.5, 0.5, 0.0, 100e-12, "20%-80%", "Gaussian",
            100.0, 100.0, 0.0, "Bit pattern", deemph_db=-3.5,
            note="VTX-DIFF-PP 0.8–1.2 V; TTX-RISE-FALL ≥ 0.125 UI (50 ps), 20-80; de-emphasis −3.5 dB.",
        ),
        Protocol(
            "PCIe Gen2 (5 GT/s)", True, 5e9, 2.5e9, -0.5, 0.5, 0.0, 50e-12, "20%-80%", "Gaussian",
            100.0, 100.0, 0.0, "Bit pattern", deemph_db=-3.5,
            note="VTX-DIFF-PP 0.8–1.2 V; TTX-RISE-FALL ≥ 0.15 UI (30 ps), 20-80; de-emphasis −3.5 or −6 dB.",
        ),
        Protocol(
            "PCIe Gen3 (8 GT/s)", True, 8e9, 4e9, -0.5, 0.5, 0.0, 38e-12, "20%-80%", "Gaussian",
            100.0, 100.0, 0.0, "Bit pattern", supports_presets=True,
            note="VTX-DIFF-PP 0.8–1.3 V; edge time is an estimate (not specified for Gen3+); presets P0–P10.",
        ),
        Protocol(
            "PCIe Gen4 (16 GT/s)", True, 16e9, 8e9, -0.5, 0.5, 0.0, 20e-12, "20%-80%", "Gaussian",
            100.0, 100.0, 0.0, "Bit pattern", supports_presets=True,
            note="VTX-DIFF-PP 0.8–1.3 V; edge time is an estimate; presets P0–P10.",
        ),
        Protocol(
            "PCIe Gen5 (32 GT/s)", True, 32e9, 16e9, -0.5, 0.5, 0.0, 11e-12, "20%-80%", "Gaussian",
            100.0, 100.0, 0.0, "Bit pattern", supports_presets=True,
            note="VTX-DIFF-PP 0.8–1.3 V; edge time is an estimate; presets P0–P10.",
        ),
        Protocol(
            "LVPECL 3.3 V clock", True, 0.0, 100e6, -0.8, 0.8, 2.0, 200e-12, "20%-80%", "Raised cosine",
            100.0, 100.0, 0.0, "Clock",
            note="VOH ≈ VCC−0.9 V, VOL ≈ VCC−1.7 V per leg (≈ 0.8 V/leg, 1.6 V diff p-p); 50 Ω to VCC−2 V "
            "per leg (= 100 Ω diff); tr/tf ≤ 200 ps 20-80 (CDCLVP1102).",
        ),
        Protocol(
            "LVCMOS 3.3 V clock", False, 0.0, 100e6, 0.0, 3.3, 0.0, 500e-12, "20%-80%", "Raised cosine",
            33.0, _HIZ, 3e-12, "Clock",
            note="0 → 3.3 V; tr/tf 50–700 ps 20-80 (LMK00804B); driver Rout ~7 Ω + series term ≈ 33 Ω; "
            "high-Z receiver with ~3 pF.",
        ),
        Protocol(
            "LVCMOS 2.5 V clock", False, 0.0, 100e6, 0.0, 2.5, 0.0, 500e-12, "20%-80%", "Raised cosine",
            33.0, _HIZ, 3e-12, "Clock", note="0 → 2.5 V; tr/tf 50–700 ps 20-80 (LMK00804B).",
        ),
        Protocol(
            "LVCMOS 1.8 V clock", False, 0.0, 100e6, 0.0, 1.8, 0.0, 600e-12, "20%-80%", "Raised cosine",
            33.0, _HIZ, 3e-12, "Clock", note="0 → 1.8 V; tr/tf 100–700 ps 20-80 (LMK00804B).",
        ),
    ]
}
