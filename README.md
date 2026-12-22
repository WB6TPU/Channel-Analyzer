# Channel Analyzer

A Python desktop app that loads a Touchstone channel model (.s2p or .s4p) and drives it with
protocol-accurate time-domain stimuli. It plots the **source EMF**, **TX pad** and **RX** waveforms.

## Install and run (Windows, Python 3.10+)

```
cd channel-analyzer
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run_app.py                          # or: python run_app.py examples\pcb_trace_10cm.s2p
```

To generate the two example channels again: `python tools\make_sample_channels.py`.
To run the tests: `pip install pytest` and then `python -m pytest tests`.

## Using it

1. **Load…** a Touchstone file.
   * For a 4-port file, choose the port mapping and the path:
     * **1→3, 2→4**: inputs on ports 1 and 2, outputs on ports 3 and 4. This is the default.
     * **1→2, 3→4**: inputs on ports 1 and 3, outputs on ports 2 and 4.
     * **Path** is either Differential (SDD21, reference 2·Z0) or one single-ended line.
   * A 2-port file is used as given, with its own reference impedance.
2. Pick a **protocol**. This fills in the levels, edge time and definition, shaping, rate, impedances and stimulus. Every field can still be edited, and the grey note shows where each value comes from.
3. Pick the **drive signal**:
   * Single pulse (width in UI)
   * Step
   * Clock (frequency)
   * Bit pattern: PRBS7/9/11/15/23/31, or a custom string such as `0011010` or `0xA5`
4. **TX equalization** (for data stimuli) can be:
   * None
   * De-emphasis in dB (PCIe Gen1/2 use −3.5 or −6 dB)
   * A PCIe preset P0–P10
   * Manual preshoot and de-emphasis

   The FFE taps used are shown under the selection.
5. **Source / load**: Zs, RL and CL. For differential signalling these are differential values.

With *Auto update* on, the plot refreshes whenever a setting changes. *File → Export* saves the waveforms as CSV or the plot as PNG. The *Channel response* tab shows insertion and return loss for the selected path.

## Model

```
Vs (EMF) ─[Zs]─ TX pad ═ channel S ═ RX ─[RL ‖ CL]─ gnd
```

* Levels are entered as the voltage at the pad into the nominal load, which is how datasheets specify them. The EMF is that level × (Zs+RL)/RL.
* The transfer functions EMF→TX and EMF→RX are built from the S-parameters with Γs and ΓL, so they include every multiple reflection. They are converted to impulse responses by IFFT and convolved with the EMF.
* Below the first file frequency, the DC point is extrapolated from the real part of the lowest point. Above the last file frequency, the response is rolled off with a raised cosine over the top 10 % of the band.
* The P/N legs view adds an ideal common mode (the *Common mode* field) to ±V/2. Mode conversion is not modelled yet.
* Edge shapes (raised cosine, Gaussian, linear, ideal) are scaled so that the selected 20–80 % or 10–90 % time equals the entered edge time, centred on the bit boundary.

## Code layout

| File | Purpose |
|---|---|
| `channel_analyzer/touchstone.py` | Touchstone 1.x / 2.0 reader and writer |
| `channel_analyzer/sparams.py` | Port mapping, mixed-mode SDD, interpolation onto the FFT grid |
| `channel_analyzer/stimulus.py` | PRBS, bit strings, edge shapes, FFE/de-emphasis, waveform builder |
| `channel_analyzer/protocols.py` | Protocol presets (see `protocol_research.md`) |
| `channel_analyzer/simulate.py` | Transfer functions, impulse response, convolution, `SimResult` |
| `channel_analyzer/eye.py` | Folded and statistical eyes, CTLE, DFE, measurements |
| `channel_analyzer/gui.py` | PySide6 + pyqtgraph user interface |

## Eye diagram

Open the **Eye diagram** tab. The eye is recomputed whenever the simulation or an eye setting changes.

| Setting | Meaning |
|---|---|
| Method | **Folded waveform**: the simulated waveform folded on the UI, using the bits actually driven. **Statistical**: built from the pulse response with random, equiprobable data, so it covers every pattern (the right choice for PRBS23/31). |
| Display | Density (persistence-style colour map) or Traces (up to 400 overlaid UIs). This applies to the folded eye only. |
| Node | RX or TX pad |
| BER target | Used by the statistical eye's contour and measurements, and by the folded eye's "height incl. noise" |
| RX noise | Gaussian rms noise at the receiver |
| TX random jitter | Set in *Drive signal*. It moves every TX edge in the simulation, and the statistical eye applies it as Gaussian sampling-phase jitter. |
| CTLE | PCIe reference form H(s) = ωp2·(s + ADC·ωp1)/((s+ωp1)(s+ωp2)). The Gen3 defaults (poles 2 and 8 GHz, ADC −9 dB) follow the reference. Gen4/5 and other protocols get scaled estimates; adjust them to your channel. |
| 1-tap DFE | Ideal DFE (no decision errors). The tap is either the first post-cursor (auto) or entered by hand. |

The eye is 2 UI wide with an ideal sampling clock. The folded eye is centred half a UI from the mean threshold crossing, like a scope. The statistical eye is centred on the pulse-response peak.

Measurements:

* **Folded eye:**
  * eye amplitude (mean 1 − mean 0, central 20 % of the UI)
  * inner eye height at the centre, and that height minus 2·Q(BER)·σ_noise
  * eye width = UI − jitter p-p at the threshold
  * jitter p-p
  * crossing %
  * threshold
* **Statistical eye:**
  * eye amplitude (2 × main cursor)
  * eye height and width at the BER target
  * total jitter at the BER target
  * worst-case (peak-distortion) eye height
  * the cyan BER contour on the plot

Limits:

* The statistical eye's BER floor is about 1e-15, so targets beyond that are not meaningful.
* RJ in the statistical eye is treated as sampling-phase jitter and assumes σ ≪ UI.
* There is no CDR and no mask yet.
