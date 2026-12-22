import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from channel_analyzer.eye import CTLE, METHOD_FOLDED, METHOD_STAT, NODE_TX, EyeOptions, compute_eye, pulse_response
from channel_analyzer.simulate import Termination, simulate
from channel_analyzer.sparams import MODE_DIFF, TwoPort, select_channel
from channel_analyzer.stimulus import StimulusSpec
from channel_analyzer.touchstone import read_touchstone

EX = os.path.join(os.path.dirname(__file__), "..", "examples")


def _num(s):  # "123.4 mV" -> volts, "12.00 ps / 0.1 UI" -> seconds
    val, unit = s.split()[:2]
    return float(val) * {"mV": 1e-3, "V": 1.0, "ps": 1e-12}[unit]


def _thru(delay=0.5e-9, loss_db_per_ghz=0.0):
    f = np.linspace(10e6, 50e9, 5000)
    s = np.zeros((len(f), 2, 2), complex)
    mag = 10 ** (-loss_db_per_ghz * f / 1e9 / 20)
    s[:, 1, 0] = s[:, 0, 1] = mag * np.exp(-2j * np.pi * f * delay)
    return TwoPort(f, s, 100.0)


def _sim(tp, rate=5e9, nbits=511, rj=0.0):
    spec = StimulusSpec(kind="Bit pattern", bit_rate=rate, pattern="PRBS9", nbits=nbits, v_low=-0.5, v_high=0.5,
                        edge_time=0.2 / rate, shape="Gaussian", rj_rms=rj)
    return simulate(tp, spec, Termination(100, 100), True)


def test_ideal_channel_open_eye():
    r = _sim(_thru())
    e = compute_eye(r, EyeOptions(method=METHOD_FOLDED))
    assert _num(e.measurements["Eye amplitude"]) == pytest.approx(1.0, rel=0.01)
    assert _num(e.measurements["Eye height (inner, centre)"]) == pytest.approx(1.0, rel=0.02)
    assert _num(e.measurements["Jitter p-p (at crossing)"]) < 0.02 * r.ui
    assert e.measurements["Crossing"].startswith("50.")
    s = compute_eye(r, EyeOptions(method=METHOD_STAT))
    assert _num(s.measurements["Eye height @ BER 1e-12"]) == pytest.approx(1.0, rel=0.02)
    assert _num(s.measurements["Eye width @ BER 1e-12"]) > 0.9 * r.ui


def test_noise_reduces_stat_height_by_2Q_sigma():
    r = _sim(_thru())
    h0 = _num(compute_eye(r, EyeOptions(method=METHOD_STAT)).measurements["Eye height @ BER 1e-12"])
    h1 = _num(compute_eye(r, EyeOptions(method=METHOD_STAT, noise_rms=5e-3)).measurements["Eye height @ BER 1e-12"])
    assert h0 - h1 == pytest.approx(2 * 7.034 * 5e-3, rel=0.08)


def test_lossy_channel_folded_vs_stat_and_dfe():
    r = _sim(_thru(loss_db_per_ghz=1.5))
    fo = compute_eye(r, EyeOptions(method=METHOD_FOLDED))
    st = compute_eye(r, EyeOptions(method=METHOD_STAT))
    # PRBS9 cannot be worse than the statistical worst case
    assert _num(fo.measurements["Eye height (inner, centre)"]) >= _num(
        st.measurements["Eye height (worst-case ISI, no noise)"]) - 1e-3
    fo_dfe = compute_eye(r, EyeOptions(method=METHOD_FOLDED, dfe=True))
    assert _num(fo_dfe.measurements["Eye height (inner, centre)"]) > _num(fo.measurements["Eye height (inner, centre)"])


def test_rj_widens_jitter():
    tp = _thru()
    j0 = _num(compute_eye(_sim(tp), EyeOptions()).measurements["Jitter p-p (at crossing)"])
    j1 = _num(compute_eye(_sim(tp, rj=2e-12), EyeOptions()).measurements["Jitter p-p (at crossing)"])
    assert j1 > j0 + 5e-12
    r = _sim(tp)
    w0 = _num(compute_eye(r, EyeOptions(method=METHOD_STAT)).measurements["Eye width @ BER 1e-12"])
    w1 = _num(compute_eye(r, EyeOptions(method=METHOD_STAT, rj_rms=2e-12)).measurements["Eye width @ BER 1e-12"])
    assert w0 - w1 == pytest.approx(2 * 7.034 * 2e-12, abs=4e-12)


def test_ctle_dc_gain_and_pulse_cursor():
    r = _sim(_thru(delay=0.5e-9))
    c = CTLE(-6.0, 1e9, 10e9)
    assert abs(c.response(np.array([0.0]))[0]) == pytest.approx(10 ** (-6 / 20))
    tq, q = pulse_response(r, EyeOptions())
    assert tq[np.argmax(q)] == pytest.approx(0.5e-9 + r.ui / 2, abs=0.1 * r.ui)


def test_sample_s4p_and_tx_node():
    t4 = read_touchstone(os.path.join(EX, "diff_channel_25cm.s4p"))
    r = _sim(select_channel(t4, MODE_DIFF), rate=8e9)
    for meth in (METHOD_FOLDED, METHOD_STAT):
        for node in ("RX", NODE_TX):
            e = compute_eye(r, EyeOptions(method=meth, node=node, ctle=CTLE(), dfe=True))
            assert np.isfinite(e.density).all()
