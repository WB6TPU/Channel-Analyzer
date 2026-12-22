"""Eye diagrams: folded-waveform and statistical (pulse-response) eyes.

Both eyes are 2 UI wide and centred on the main cursor, i.e. the sampling
phase at which the single-symbol (pulse) response peaks.  The sampling clock is
ideal: fixed UI, aligned to that cursor.

Optional RX equalization:
  * CTLE, PCIe reference form
        H(s) = ωp2 · (s + ADC·ωp1) / ((s + ωp1)(s + ωp2))
    DC gain = ADC, ≈ 0 dB between the poles.
  * 1-tap DFE: subtracts d1·s[k-1] for the whole UI, with s = ±1 the
    transmitted bits.  That is an ideal DFE with no decision errors.
    d1 = 'auto' uses the first post-cursor of the pulse response.

Noise (RX, Gaussian rms) widens the voltage distribution.  Random jitter in
the statistical eye is applied as Gaussian sampling-phase jitter.  In the
folded eye it is applied to the TX edges by the stimulus generator.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve
from scipy.special import erfcinv

from .simulate import SimResult
from .stimulus import STIM_CLOCK, STIM_PATTERN, unit_edge

NODE_RX = "RX"
NODE_TX = "TX pad"
METHOD_FOLDED = "Folded waveform"
METHOD_STAT = "Statistical"


@dataclass
class CTLE:
    adc_db: float = -9.0
    fp1: float = 2e9
    fp2: float = 8e9

    def response(self, f: np.ndarray) -> np.ndarray:
        s = 2j * np.pi * f
        w1, w2 = 2 * np.pi * self.fp1, 2 * np.pi * self.fp2
        adc = 10 ** (self.adc_db / 20)
        return w2 * (s + adc * w1) / ((s + w1) * (s + w2))


# Reference-CTLE defaults per protocol.  Gen3 matches the PCIe reference
# (poles 2 GHz and 8 GHz, ADC −6…−12 dB).  Gen4/Gen5 are scaled estimates.
CTLE_DEFAULTS = {
    "PCIe Gen3 (8 GT/s)": CTLE(-9.0, 2e9, 8e9),
    "PCIe Gen4 (16 GT/s)": CTLE(-9.0, 2e9, 16e9),
    "PCIe Gen5 (32 GT/s)": CTLE(-10.0, 4e9, 32e9),
}


@dataclass
class EyeOptions:
    method: str = METHOD_FOLDED
    node: str = NODE_RX
    ctle: CTLE | None = None
    dfe: bool = False
    dfe_tap: float | None = None  # V; None = auto
    noise_rms: float = 0.0  # V
    rj_rms: float = 0.0  # s (used by the statistical eye; the folded eye takes jitter from the stimulus)
    ber: float = 1e-12
    samples_per_ui: int = 128
    v_bins: int = 400


@dataclass
class EyeResult:
    method: str
    ui: float
    x: np.ndarray  # (nx,) time axis, s, from -UI to +UI (0 = sampling instant)
    v: np.ndarray  # (nv,) voltage bin centres, V
    density: np.ndarray  # (nx, nv) hit count / probability (for the image)
    traces: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)  # folded only (x, v) with NaN breaks
    ber_map: np.ndarray | None = None  # (nx, nv) statistical only
    measurements: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    v_threshold: float = 0.0
    dfe_tap: float = 0.0


# ---------------------------------------------------------------------------
# responses
# ---------------------------------------------------------------------------
def _transfer(res: SimResult, opts: EyeOptions) -> np.ndarray:
    H = res.H_rx if opts.node == NODE_RX else res.H_tx
    if opts.ctle is not None and opts.node == NODE_RX:
        H = H * opts.ctle.response(res.f)
    return H


def _impulse(res: SimResult, opts: EyeOptions) -> np.ndarray:
    n = 2 * (len(res.f) - 1)
    return np.fft.irfft(_transfer(res, opts), n)


def equalized_waveform(res: SimResult, opts: EyeOptions) -> np.ndarray:
    """Node waveform, after the CTLE if one is enabled (no DFE)."""
    if opts.node == NODE_TX:
        return res.tx
    if opts.ctle is None:
        return res.rx
    H = _transfer(res, opts)
    h = np.fft.irfft(H, 2 * (len(res.f) - 1))
    v0 = res.emf[0]
    n = len(res.emf)
    return fftconvolve(res.emf - v0, h)[:n] + v0 * np.real(H[0])


def mid_level(res: SimResult, opts: EyeOptions) -> float:
    """Decision threshold: the DC response to the mid-level of the EMF."""
    sp = res.spec
    mid_emf = 0.5 * (sp.v_high + sp.v_low) * res.emf_scale
    return float(mid_emf * np.real(_transfer(res, opts)[0]))


def pulse_response(res: SimResult, opts: EyeOptions):
    """Single-symbol response q(t) for a +1 symbol (the bit-1 half swing above mid).

    Returns (t, q).  t = 0 is the start of the symbol at the source.  TX FFE
    is included.
    """
    sp = res.spec
    ui, dt = res.ui, res.dt
    edge, half = unit_edge(sp.shape, sp.edge_time, sp.edge_def)
    t_start = -(half + 2 * ui)
    n = int(np.ceil((ui + 2 * half + 4 * ui) / dt)) + 1
    t = t_start + np.arange(n) * dt
    amp = 0.5 * (sp.v_high - sp.v_low) * res.emf_scale
    x = amp * (edge(t) - edge(t - ui))
    h = _impulse(res, opts)
    q = fftconvolve(x, h)
    tq = t_start + np.arange(len(q)) * dt
    if sp.ffe is not None and sp.kind != STIM_CLOCK:
        cm1, c0, cp1 = sp.ffe

        def at(tt):
            return np.interp(tt, tq, q, left=0.0, right=0.0)

        q = cm1 * at(tq + ui) + c0 * at(tq) + cp1 * at(tq - ui)
    # trim trailing negligible part
    big = np.nonzero(np.abs(q) > 1e-5 * np.max(np.abs(q)))[0]
    if len(big):
        q = q[: big[-1] + 1]
        tq = tq[: big[-1] + 1]
    return tq, q


def cursor_time(tq: np.ndarray, q: np.ndarray) -> float:
    return float(tq[int(np.argmax(q))])


def _q_ber(ber: float) -> float:
    """Gaussian Q-factor for a BER: Q such that 0.5·erfc(Q/√2) = BER."""
    return float(np.sqrt(2) * erfcinv(2 * ber))


# ---------------------------------------------------------------------------
# folded eye
# ---------------------------------------------------------------------------
def folded_eye(res: SimResult, opts: EyeOptions) -> EyeResult:
    sp = res.spec
    if sp.kind not in (STIM_PATTERN, STIM_CLOCK):
        raise ValueError("The folded eye needs a bit-pattern or clock stimulus. "
                         "Use the statistical eye for a pulse or step.")
    ui = res.ui
    tq, q = pulse_response(res, opts)
    tc = cursor_time(tq, q)
    y = equalized_waveform(res, opts)
    t = res.t
    bits = res.bits.astype(int)
    nb = len(bits)
    sym = 2.0 * bits - 1.0

    # Resample onto a fine uniform grid aligned to the cursor times
    spu = opts.samples_per_ui
    k_first, k_last = 1, nb - 2  # skip the very first/last bit (window would run off)
    t_center0 = res.t0 + tc  # sampling instant of bit 0 (pulse-response cursor)
    # Scope convention: centre the eye half a UI from the mean threshold crossing.
    cross_t = _crossings(t, y, mid_level(res, opts), t_center0 + 0.5 * ui, t_center0 + (nb - 1.5) * ui)
    ph = np.zeros(0)
    if len(cross_t):
        ph = np.mod(cross_t - (t_center0 + ui / 2) + ui / 2, ui) - ui / 2  # rel. to nominal crossing
        shift = float(np.angle(np.mean(np.exp(2j * np.pi * ph / ui))) * ui / (2 * np.pi))  # circular mean
        t_center0 += shift
        ph = np.mod(ph - shift + ui / 2, ui) - ui / 2
    if t_center0 + (k_last + 1) * ui > t[-1]:
        k_last = int((t[-1] - t_center0) / ui) - 1
    if k_last - k_first < 2:
        raise ValueError("Too few bits for an eye; increase the number of bits.")
    xs = (np.arange(2 * spu + 1) / spu - 1.0) * ui  # -UI … +UI
    ks = np.arange(k_first, k_last + 1)
    tt = t_center0 + ks[:, None] * ui + xs[None, :]
    seg = np.interp(tt, t, y)  # (nk, 2spu+1)

    # Ideal DFE: in each UI subtract d1·s[k-1]
    d1 = 0.0
    if opts.dfe and opts.node == NODE_RX:
        if opts.dfe_tap is None:
            d1 = float(np.interp(tc + ui, tq, q))
        else:
            d1 = opts.dfe_tap
        # for sample offset x in window of bit k, owning bit = k + round(x/UI)
        own = ks[:, None] + np.round(xs[None, :] / ui).astype(int)
        prev = np.clip(own - 1, 0, nb - 1)
        seg = seg - d1 * sym[prev]

    centre = seg[:, spu]
    is1 = bits[ks] == 1
    m = {}
    notes = []
    if is1.all() or (~is1).all():
        raise ValueError("The pattern has no 0/1 mix to form an eye.")

    # centre-window statistics (central 20 % of the UI, scope style)
    w = max(1, int(0.1 * spu))
    cwin = seg[:, spu - w: spu + w + 1]
    mean1 = float(cwin[is1].mean())
    mean0 = float(cwin[~is1].mean())
    vth = 0.5 * (mean1 + mean0)
    inner = float(centre[is1].min() - centre[~is1].max())
    amp = mean1 - mean0

    # jitter and crossing level from the threshold crossings found above
    if len(ph):
        jpp = float(ph.max() - ph.min())
        k_tr = ks[:-1][bits[ks[:-1]] != bits[ks[:-1] + 1]]
        vx = np.interp(t_center0 + k_tr * ui + ui / 2 + float(ph.mean()), t, y)
        cross_pct = 100.0 * (float(vx.mean()) - mean0) / amp if amp != 0 and len(vx) else float("nan")
        width = ui - jpp
    else:
        jpp = width = cross_pct = float("nan")

    m["Eye amplitude"] = _fmt_v(amp)
    m["Eye height (inner, centre)"] = _fmt_v(inner)
    if opts.noise_rms > 0:
        qb = _q_ber(opts.ber)
        m[f"Eye height incl. noise @ BER {opts.ber:.0e}"] = _fmt_v(inner - 2 * qb * opts.noise_rms)
    m["Eye width (at threshold)"] = _fmt_t(width, ui)
    m["Jitter p-p (at crossing)"] = _fmt_t(jpp, ui)
    m["Crossing"] = f"{cross_pct:.1f} %" if np.isfinite(cross_pct) else "—"
    m["Threshold"] = _fmt_v(vth)
    if opts.dfe and opts.node == NODE_RX:
        m["DFE tap d1"] = _fmt_v(d1)
    m["UIs in eye"] = f"{len(ks)}"
    if inner <= 0:
        notes.append("The eye is closed at the sampling instant.")

    # density image
    lo = float(seg.min())
    hi = float(seg.max())
    pad = 0.08 * (hi - lo + 1e-12) + 4 * opts.noise_rms
    vedges = np.linspace(lo - pad, hi + pad, opts.v_bins + 1)
    vc = 0.5 * (vedges[1:] + vedges[:-1])
    # fill between consecutive samples so steep edges are not dotted
    vstep = vedges[1] - vedges[0]
    jump = float(np.max(np.abs(np.diff(seg, axis=1)))) / vstep if seg.shape[1] > 1 else 1.0
    fine = int(np.clip(np.ceil(jump), 4, max(4, int(6e6 / max(seg.size, 1)))))
    xf = np.linspace(xs[0], xs[-1], (len(xs) - 1) * fine + 1)
    segf = np.empty((seg.shape[0], len(xf)))
    for i in range(seg.shape[0]):
        segf[i] = np.interp(xf, xs, seg[i])
    dens = np.zeros((len(xs), opts.v_bins))
    xi = np.repeat(np.round(np.arange(len(xf)) / fine).astype(int)[None, :], seg.shape[0], 0)
    vi = np.clip(np.searchsorted(vedges, segf) - 1, 0, opts.v_bins - 1)
    np.add.at(dens, (xi.ravel(), vi.ravel()), 1.0)
    if opts.noise_rms > 0:
        dens = _gauss_blur_axis1(dens, opts.noise_rms / (vedges[1] - vedges[0]))

    # traces (limit count for speed)
    traces = []
    nmax = 400
    sel = np.linspace(0, seg.shape[0] - 1, min(nmax, seg.shape[0])).astype(int)
    xx = np.concatenate([np.append(xs, np.nan) for _ in sel])
    vv = np.concatenate([np.append(seg[i], np.nan) for i in sel])
    traces.append((xx, vv))

    if sp.kind == STIM_PATTERN and sp.pattern in ("PRBS23", "PRBS31"):
        notes.append(f"Only {nb} bits of {sp.pattern} were simulated; the statistical eye covers all patterns.")
    return EyeResult(METHOD_FOLDED, ui, xs, vc, dens, traces, None, m, notes, vth, d1)


def _crossings(t, y, vth, t_lo, t_hi):
    i0 = np.searchsorted(t, t_lo)
    i1 = np.searchsorted(t, t_hi)
    tt, yy = t[i0:i1], y[i0:i1] - vth
    idx = np.nonzero(np.sign(yy[:-1]) * np.sign(yy[1:]) < 0)[0]
    if not len(idx):
        return np.zeros(0)
    frac = yy[idx] / (yy[idx] - yy[idx + 1])
    tc = tt[idx] + frac * (tt[idx + 1] - tt[idx])
    return tc


def _gauss_blur_axis1(a: np.ndarray, sigma_bins: float) -> np.ndarray:
    if sigma_bins <= 0.3:
        return a
    n = a.shape[1]
    k = np.arange(-int(5 * sigma_bins) - 1, int(5 * sigma_bins) + 2)
    g = np.exp(-0.5 * (k / sigma_bins) ** 2)
    g /= g.sum()
    out = np.apply_along_axis(lambda r: np.convolve(r, g, mode="same"), 1, a)
    return out[:, :n]


# ---------------------------------------------------------------------------
# statistical eye
# ---------------------------------------------------------------------------
def statistical_eye(res: SimResult, opts: EyeOptions) -> EyeResult:
    ui = res.ui
    tq, q = pulse_response(res, opts)
    tc = cursor_time(tq, q)
    P = opts.samples_per_ui
    phases = (np.arange(P) / P - 0.5) * ui  # one UI, centred on the cursor
    k_lo = int(np.floor((tq[0] - tc) / ui)) - 1
    k_hi = int(np.ceil((tq[-1] - tc) / ui)) + 1
    ks = np.arange(k_lo, k_hi + 1)
    cur = np.interp(tc + phases[:, None] + ks[None, :] * ui, tq, q, left=0.0, right=0.0)  # (P, K)
    main = cur[:, ks == 0][:, 0]
    isi = cur[:, ks != 0]
    kk = ks[ks != 0]
    d1 = 0.0
    if opts.dfe and opts.node == NODE_RX:
        d1 = float(np.interp(tc + ui, tq, q)) if opts.dfe_tap is None else opts.dfe_tap
        isi[:, kk == 1] -= d1
    # drop negligible cursors
    keep = np.max(np.abs(isi), axis=0) > 1e-4 * np.max(np.abs(main))
    isi = isi[:, keep]

    # voltage grid (relative to the threshold)
    span = np.max(np.abs(main) + np.sum(np.abs(isi), axis=1)) + 8 * opts.noise_rms
    nb = 4096
    L = 2.2 * span
    dv = L / nb
    v_rel = (np.arange(nb) - nb // 2) * dv
    w = 2 * np.pi * np.fft.fftfreq(nb, dv)

    # Characteristic function of the ISI, Π cos(ω c_k).  Cursors are rounded to
    # the voltage grid so that the inverse FFT gives exact on-grid deltas (no
    # Gibbs ringing); the rounding error is at most dv/2 per cursor.
    isi_r = np.round(isi / dv) * dv
    main_r = np.round(main / dv) * dv
    cf = np.ones((P, nb))
    for j in range(isi_r.shape[1]):
        cf *= np.cos(w[None, :] * isi_r[:, j:j + 1])
    cf1 = cf * np.exp(-1j * w[None, :] * main_r[:, None])
    cf0 = cf * np.exp(+1j * w[None, :] * main_r[:, None])
    p1 = np.clip(np.real(np.fft.fftshift(np.fft.ifft(cf1, axis=1), axes=1)), 0, None)
    p0 = np.clip(np.real(np.fft.fftshift(np.fft.ifft(cf0, axis=1), axes=1)), 0, None)
    p1[p1 < 1e-14 * p1.max(axis=1, keepdims=True)] = 0.0
    p0[p0 < 1e-14 * p0.max(axis=1, keepdims=True)] = 0.0
    if opts.noise_rms > 0.3 * dv:  # Gaussian RX noise: positive, normalised kernel
        p1 = gaussian_filter1d(p1, opts.noise_rms / dv, axis=1, mode="constant", truncate=10.0)
        p0 = gaussian_filter1d(p0, opts.noise_rms / dv, axis=1, mode="constant", truncate=10.0)
    p1 /= p1.sum(axis=1, keepdims=True)
    p0 /= p0.sum(axis=1, keepdims=True)

    if opts.rj_rms > 0:  # sampling-phase jitter: circular Gaussian blur along phase
        p1 = _phase_blur(p1, opts.rj_rms / (ui / P))
        p0 = _phase_blur(p0, opts.rj_rms / (ui / P))

    # BER at each (phase, v): P(one below v) + P(zero above v), equiprobable bits
    c1 = np.cumsum(p1, axis=1)
    t0 = np.cumsum(p0[:, ::-1], axis=1)[:, ::-1]  # P(zero ≥ v), summed from the top to keep tail precision
    t0 = np.concatenate([t0[:, 1:], np.zeros((P, 1))], axis=1)  # strictly above v
    ber = 0.5 * (c1 + t0)
    ber = np.clip(ber, 1e-300, 1)

    vth = mid_level(res, opts)
    v_abs = vth + v_rel
    # trim the voltage grid to where there is probability mass
    dens1 = 0.5 * (p1 + p0)
    mass = dens1.max(axis=0) > 1e-14
    idx = np.nonzero(mass)[0]
    lo_i = max(0, idx[0] - 20)
    hi_i = min(nb, idx[-1] + 21)

    # measurements at the BER target
    mid_col = P // 2
    good = ber[mid_col] < opts.ber
    h_ber = _longest_run(good) * dv
    i_th = nb // 2
    good_t = ber[:, i_th] < opts.ber
    w_ber = _run_containing(good_t, mid_col) * (ui / P)
    m = {
        "Eye amplitude (2·main cursor)": _fmt_v(2 * main[mid_col]),
        f"Eye height @ BER {opts.ber:.0e}": _fmt_v(h_ber),
        f"Eye width @ BER {opts.ber:.0e}": _fmt_t(w_ber, ui),
        f"Total jitter @ BER {opts.ber:.0e}": _fmt_t(ui - w_ber, ui),
        "Eye height (worst-case ISI, no noise)": _fmt_v(2 * (main[mid_col] - np.sum(np.abs(isi[mid_col])))),
        "Threshold": _fmt_v(vth),
        "Cursors used": f"{isi.shape[1] + 1}",
    }
    if opts.dfe and opts.node == NODE_RX:
        m["DFE tap d1"] = _fmt_v(d1)
    notes = ["The statistical eye assumes random, equiprobable data. The chosen pattern is not used."]
    if h_ber <= 0:
        notes.append(f"The eye is closed at BER {opts.ber:.0e}.")

    # tile one UI to two (−UI … +UI)
    x = (np.arange(2 * P + 1) / P - 1.0) * ui
    tile = np.r_[np.arange(P // 2, P), np.arange(P), np.arange(0, P // 2 + 1)]
    dens = dens1[tile][:, lo_i:hi_i]
    ber2 = ber[tile][:, lo_i:hi_i]
    return EyeResult(METHOD_STAT, ui, x, v_abs[lo_i:hi_i], dens, [], ber2, m, notes, vth, d1)


def _phase_blur(p: np.ndarray, sigma_cols: float) -> np.ndarray:
    """Circular Gaussian blur along axis 0 with a positive, normalised kernel."""
    if sigma_cols < 0.05:
        return p
    r = int(np.ceil(9 * sigma_cols))
    k = np.arange(-r, r + 1)
    # integrate the Gaussian over each column so narrow kernels stay accurate
    from scipy.special import erf
    edges = (np.append(k, r + 1) - 0.5) / (np.sqrt(2) * sigma_cols)
    g = 0.5 * np.diff(erf(edges))
    g /= g.sum()
    out = np.zeros_like(p)
    for kk, gg in zip(k, g):
        out += gg * np.roll(p, kk, axis=0)
    return out


def _longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for b in mask:
        cur = cur + 1 if b else 0
        best = max(best, cur)
    return best


def _run_containing(mask: np.ndarray, i: int) -> int:
    if not mask[i]:
        return 0
    lo = i
    while lo > 0 and mask[lo - 1]:
        lo -= 1
    hi = i
    while hi < len(mask) - 1 and mask[hi + 1]:
        hi += 1
    return hi - lo + 1


def _fmt_v(v: float) -> str:
    if not np.isfinite(v):
        return "—"
    return f"{v * 1e3:.1f} mV" if abs(v) < 1 else f"{v:.3f} V"


def _fmt_t(t: float, ui: float) -> str:
    if not np.isfinite(t):
        return "—"
    return f"{t * 1e12:.2f} ps / {t / ui:.3f} UI"


def compute_eye(res: SimResult, opts: EyeOptions) -> EyeResult:
    if opts.method == METHOD_STAT:
        return statistical_eye(res, opts)
    return folded_eye(res, opts)
