"""Touchstone (.sNp) reader.

Supports Touchstone 1.x files (any port count) and the common subset of
Touchstone 2.0 ([Version], [Number of Ports], [Network Data], [Two-Port Data
Order], [Reference]).  Data formats RI, MA and DB; frequency units Hz/kHz/MHz/GHz;
parameter type S (Y/Z/H/G files are rejected with a clear error).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np

_FREQ_MULT = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9, "THZ": 1e12}


@dataclass
class Touchstone:
    """S-parameter data read from a Touchstone file.

    Attributes:
        freq:  (F,) frequencies in Hz, ascending.
        s:     (F, N, N) complex S-matrix, s[:, i, j] = S(i+1)(j+1).
        z0:    reference impedance per port (N,), ohms.
        path:  source file path.
        comments: comment lines from the file (without the leading '!').
    """

    freq: np.ndarray
    s: np.ndarray
    z0: np.ndarray
    path: str = ""
    comments: list[str] = field(default_factory=list)

    @property
    def nports(self) -> int:
        return self.s.shape[1]

    def summary(self) -> str:
        f = self.freq
        df = np.diff(f)
        step = f"{np.median(df) / 1e6:.4g} MHz" if len(df) else "n/a"
        return (
            f"{os.path.basename(self.path)}: {self.nports}-port, {len(f)} points, "
            f"{f[0] / 1e9:.4g} – {f[-1] / 1e9:.4g} GHz (step ≈ {step}), "
            f"Z0 = {', '.join(f'{z:g}' for z in np.unique(self.z0))} Ω"
        )


def _ports_from_name(path: str) -> int | None:
    m = re.search(r"\.s(\d+)p$", path.lower())
    return int(m.group(1)) if m else None


def read_touchstone(path: str) -> Touchstone:
    """Read a Touchstone file and return a :class:`Touchstone` object."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        raw_lines = fh.readlines()

    nports = _ports_from_name(path)
    unit_mult = 1e9  # Touchstone default is GHz
    fmt = "MA"
    ptype = "S"
    r_ref = 50.0
    ref_list: list[float] | None = None
    two_port_order = "12_21"
    comments: list[str] = []
    numbers: list[float] = []
    option_seen = False
    in_reference = False

    for line in raw_lines:
        if "!" in line:
            line, comment = line.split("!", 1)
            comments.append(comment.rstrip("\n"))
        line = line.strip()
        if not line:
            continue

        if line.startswith("#"):
            if option_seen:
                continue  # only the first option line counts
            option_seen = True
            toks = line[1:].upper().split()
            i = 0
            while i < len(toks):
                t = toks[i]
                if t in _FREQ_MULT:
                    unit_mult = _FREQ_MULT[t]
                elif t in ("S", "Y", "Z", "H", "G"):
                    ptype = t
                elif t in ("RI", "MA", "DB"):
                    fmt = t
                elif t == "R" and i + 1 < len(toks):
                    r_ref = float(toks[i + 1])
                    i += 1
                i += 1
            continue

        if line.startswith("["):
            kw_match = re.match(r"\[([^\]]+)\]\s*(.*)", line)
            if not kw_match:
                continue
            kw = kw_match.group(1).strip().upper()
            rest = kw_match.group(2).strip()
            in_reference = False
            if kw == "NUMBER OF PORTS":
                nports = int(rest)
            elif kw == "TWO-PORT DATA ORDER":
                two_port_order = rest.strip()
            elif kw == "REFERENCE":
                ref_list = [float(x) for x in rest.split()] if rest else []
                in_reference = True
            elif kw == "MATRIX FORMAT" and rest.upper() != "FULL":
                raise ValueError(
                    f"Touchstone 2 '[Matrix Format] {rest}' is not supported (only Full)."
                )
            continue

        if in_reference and ref_list is not None and nports and len(ref_list) < nports:
            ref_list.extend(float(x) for x in line.split())
            continue

        numbers.extend(float(x) for x in line.split())

    if ptype != "S":
        raise ValueError(f"Only S-parameter files are supported (file contains {ptype}-parameters).")
    if not nports:
        raise ValueError("Cannot determine the port count (expected a .sNp file name or [Number of Ports]).")

    per_point = 1 + 2 * nports * nports
    if len(numbers) % per_point != 0:
        raise ValueError(
            f"Data length {len(numbers)} is not a multiple of {per_point} values per frequency "
            f"for a {nports}-port file. Is the port count right?"
        )
    data = np.asarray(numbers, dtype=float).reshape(-1, per_point)
    freq = data[:, 0] * unit_mult
    a = data[:, 1::2]
    b = data[:, 2::2]
    if fmt == "RI":
        vals = a + 1j * b
    elif fmt == "MA":
        vals = a * np.exp(1j * np.deg2rad(b))
    else:  # DB
        vals = 10 ** (a / 20.0) * np.exp(1j * np.deg2rad(b))

    s = vals.reshape(-1, nports, nports)  # row-major: S11 S12 ... S1N S21 ...
    if nports == 2 and two_port_order.replace(" ", "") != "21_12":
        # Touchstone 1 (and 2.0 with order 12_21) 2-ports are stored S11 S21 S12 S22.
        s = s.transpose(0, 2, 1)

    order = np.argsort(freq)
    freq, s = freq[order], s[order]
    # drop duplicate frequencies (keep first)
    keep = np.concatenate([[True], np.diff(freq) > 0])
    freq, s = freq[keep], s[keep]

    if ref_list:
        z0 = np.asarray(ref_list[:nports], dtype=float)
    else:
        z0 = np.full(nports, r_ref)

    return Touchstone(freq=freq, s=s, z0=z0, path=path, comments=comments)


def write_touchstone(path: str, freq: np.ndarray, s: np.ndarray, z0: float = 50.0, comment: str = "") -> None:
    """Write a Touchstone 1.x file in RI format (Hz)."""
    n = s.shape[1]
    with open(path, "w", encoding="utf-8") as fh:
        for c in comment.splitlines():
            fh.write(f"! {c}\n")
        fh.write(f"# HZ S RI R {z0:g}\n")
        for k, f in enumerate(freq):
            m = s[k].T if n == 2 else s[k]  # 2-port order S11 S21 S12 S22
            vals = m.reshape(-1)
            parts = [f"{f:.10g}"]
            for i, v in enumerate(vals):
                parts.append(f"{v.real:.9e} {v.imag:.9e}")
                if n > 2 and (i + 1) % 4 == 0 and (i + 1) < len(vals):
                    parts.append("\n")
            fh.write(" ".join(parts).replace(" \n ", "\n") + "\n")
