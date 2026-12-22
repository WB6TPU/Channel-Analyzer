import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from channel_analyzer.protocols import PROTOCOLS
from channel_analyzer.simulate import Termination, simulate
from channel_analyzer.sparams import MODE_DIFF, MODE_SE_P, TwoPort, mixed_mode, select_channel
from channel_analyzer.stimulus import (
    PCIE_PRESETS, PRBS_POLY, StimulusSpec, apply_ffe, build_stimulus, ffe_taps,
    measure_edge_time, parse_bit_string, prbs, unit_edge,
)
from channel_analyzer.touchstone import read_touchstone, write_touchstone

EX = os.path.join(os.path.dirname(__file__), "..", "examples")


# ---------------------------------------------------------------- PRBS
@pytest.mark.parametrize("name", ["PRBS7", "PRBS9", "PRBS11", "PRBS15"])
def test_prbs_period_and_balance(name):
    n = PRBS_POLY[name][0]
    period = 2**n - 1
    seq = prbs(name, 2 * period)
    assert np.array_equal(seq[:period], seq[period:])
    assert seq[:period].sum() == 2 ** (n - 1)  # one more 1 than 0
    # no shorter period
    for p in (period // 7, period // 3):
        if p:
            assert not np.array_equal(seq[:p], seq[p:2 * p])


def test_prbs_long_run_lengths():
    # PRBS-n contains exactly one run of n ones
    for name in ("PRBS7", "PRBS9"):
        n = PRBS_POLY[name][0]
        s = "".join(map(str, prbs(name, 2**n - 1)))
        assert "1" * n in s and "1" * (n + 1) not in s + s[:n]


def test_bit_string():
    assert parse_bit_string("01 10_1").tolist() == [0, 1, 1, 0, 1]
    assert parse_bit_string("0xA").tolist() == [1, 0, 1, 0]
    with pytest.raises(ValueError):
        parse_bit_string("0120")


# ---------------------------------------------------------------- edges
@pytest.mark.parametrize("shape", ["Raised cosine", "Gaussian", "Linear ramp"])
@pytest.mark.parametrize("edge_def,lo,hi", [("20%-80%", 0.2, 0.8), ("10%-90%", 0.1, 0.9)])
def test_edge_time_matches(shape, edge_def, lo, hi):
    tr = 100e-12
    f, span = unit_edge(shape, tr, edge_def)
    t = np.linspace(-1e-9, 1e-9, 200001)
    v = f(t)
    assert measure_edge_time(t, v, lo, hi) == pytest.approx(tr, rel=1e-3)
    assert np.interp(0.0, t, v) == pytest.approx(0.5, abs=1e-6)


def test_stimulus_levels_and_edges():
    spec = StimulusSpec(kind="Clock", clock_freq=100e6, nbits=6, v_low=0, v_high=3.3,
                        edge_time=500e-12, shape="Raised cosine")
    st = build_stimulus(spec, 1e-12)
    assert st.v.min() == pytest.approx(0, abs=1e-9)
    assert st.v.max() == pytest.approx(3.3, abs=1e-9)
    # first rising edge 20-80 time
    i = np.searchsorted(st.t, st.t0 + 2e-9)
    tt, vv = st.t[:i], st.v[:i] / 3.3
    assert measure_edge_time(tt, vv, 0.2, 0.8) == pytest.approx(500e-12, rel=1e-2)


# ---------------------------------------------------------------- FFE
@pytest.mark.parametrize("preset", list(PCIE_PRESETS))
def test_ffe_presets_round_trip(preset):
    ps, de = PCIE_PRESETS[preset]
    cm1, c0, cp1 = ffe_taps(ps, de)
    assert abs(cm1) + c0 + abs(cp1) == pytest.approx(1.0)
    vss = c0 + cm1 + cp1
    vtrans = c0 + cm1 - cp1
    vpre = c0 - cm1 + cp1
    assert 20 * np.log10(vss / vtrans) == pytest.approx(-abs(de), abs=1e-9)
    assert 20 * np.log10(vpre / vss) == pytest.approx(ps, abs=1e-9)


def test_ffe_p7_known_coefficients():
    cm1, c0, cp1 = ffe_taps(3.5, -6.0)
    assert (cm1, c0, cp1) == pytest.approx((-0.1, 0.7, -0.2), abs=0.002)


def test_apply_ffe_deemphasis_levels():
    taps = ffe_taps(0, -6.0)
    y = apply_ffe(np.array([-1, -1, 1, 1, 1, -1.0]), taps)
    assert y[2] == pytest.approx(1.0)  # transition bit is full swing
    assert y[3] == pytest.approx(0.5, abs=0.01)  # -6 dB


# ---------------------------------------------------------------- touchstone / mixed mode
def test_touchstone_round_trip(tmp_path):
    f = np.array([1e9, 2e9, 3e9])
    rng = np.random.default_rng(0)
    for n in (2, 4):
        s = rng.normal(size=(3, n, n)) + 1j * rng.normal(size=(3, n, n))
        p = tmp_path / f"x.s{n}p"
        write_touchstone(str(p), f, s, 50)
        ts = read_touchstone(str(p))
        assert ts.nports == n
        assert np.allclose(ts.s, s, atol=1e-8)
        assert np.allclose(ts.freq, f)


def test_touchstone_formats(tmp_path):
    p = tmp_path / "a.s2p"
    p.write_text("! test\n# GHz S DB R 75\n1 -1 0  -3 90  -3 90  -1 0\n")
    ts = read_touchstone(str(p))
    assert ts.z0[0] == 75 and ts.freq[0] == 1e9
    assert abs(ts.s[0, 1, 0]) == pytest.approx(10 ** (-3 / 20))
    assert np.angle(ts.s[0, 1, 0], deg=True) == pytest.approx(90)


def test_mixed_mode_ideal_pair():
    # two ideal, uncoupled thru lines: SDD21 = SCC21 = line S21, no mode conversion
    s21 = np.exp(-1j * 0.3)
    s = np.zeros((1, 4, 4), complex)
    s[0, 2, 0] = s[0, 0, 2] = s[0, 3, 1] = s[0, 1, 3] = s21
    smm = mixed_mode(s, (1, 2, 3, 4))
    assert smm[0, 1, 0] == pytest.approx(s21)
    assert smm[0, 3, 2] == pytest.approx(s21)
    assert abs(smm[0, 3, 0]) < 1e-12


# ---------------------------------------------------------------- simulation
def _ideal_thru(delay=1e-9, z0=50.0):
    f = np.linspace(10e6, 40e9, 4000)
    s = np.zeros((len(f), 2, 2), complex)
    s[:, 1, 0] = s[:, 0, 1] = np.exp(-2j * np.pi * f * delay)
    return TwoPort(f, s, z0)


def test_sim_matched_thru_is_delayed_half_emf():
    tp = _ideal_thru(1e-9)
    spec = StimulusSpec(kind="Step", bit_rate=1e9, nbits=6, v_low=0, v_high=1, edge_time=100e-12,
                        shape="Gaussian")
    r = simulate(tp, spec, Termination(50, 50), False)
    assert r.emf.max() == pytest.approx(2.0, rel=1e-3)  # 1 V into 50 Ω load from 50 Ω source
    assert r.tx[-1] == pytest.approx(1.0, abs=0.01)
    assert r.rx[-1] == pytest.approx(1.0, abs=0.01)
    assert r.delay == pytest.approx(1e-9, abs=3 * r.dt)
    # RX is TX shifted by the delay
    k = int(round(1e-9 / r.dt))
    assert np.max(np.abs(r.rx[k:] - r.tx[:-k])) < 0.03


def test_sim_open_end_doubles():
    tp = _ideal_thru(1e-9)
    spec = StimulusSpec(kind="Step", bit_rate=1e9, nbits=10, v_low=0, v_high=1, edge_time=100e-12)
    r = simulate(tp, spec, Termination(50, 1e9), False)
    # with high-Z load the EMF equals the level; RX settles to the EMF, TX first steps to half
    assert r.rx[-1] == pytest.approx(1.0, abs=0.01)
    i = np.searchsorted(r.t, r.t0 + 1.0e-9)
    assert r.tx[i] == pytest.approx(0.5, abs=0.02)


def test_sim_sample_files_run():
    t4 = read_touchstone(os.path.join(EX, "diff_channel_25cm.s4p"))
    for name, p in PROTOCOLS.items():
        tp = select_channel(t4, MODE_DIFF if p.differential else MODE_SE_P)
        kind = p.default_stimulus
        spec = StimulusSpec(kind=kind, bit_rate=p.bit_rate or 1e9, clock_freq=p.clock_freq, nbits=64,
                            pattern="PRBS31", v_low=p.v_low, v_high=p.v_high, edge_time=p.edge_time,
                            edge_def=p.edge_def, shape=p.shape)
        r = simulate(tp, spec, Termination(p.z_source, p.r_load, p.c_load), p.differential, p.v_cm)
        assert np.all(np.isfinite(r.rx)), name
        assert len(r.t) == len(r.rx) == len(r.tx) == len(r.emf)
