# Robinson Lab — Neural Signal Monitor

Real-time, multi-channel signal visualization GUI built with [DearPyGui](https://github.com/hoffstadt/dearpygui).

Simulates four neural frequency bands as a stand-in for live data from a wireless Bluetooth implant, with interactive DSP filtering and channel controls.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│  Producer Thread (background, daemon)                   │
│                                                         │
│  _make_sample(t)  →  ring-buffer write  (buf_lock)     │
│  500 Hz, deadline-based sleep                           │
└────────────────────────┬────────────────────────────────┘
                         │  shared deques (lock-protected snapshot)
┌────────────────────────▼────────────────────────────────┐
│  Main / Render Thread                                   │
│                                                         │
│  snapshot buffers  →  decimate  →  DSP filter          │
│  →  dpg.set_value(series)  →  dpg.render_frame()       │
│  ~60 fps                                                │
└─────────────────────────────────────────────────────────┘
```

**Why two threads?**
DearPyGui's render loop must run on the main thread and must never block. Generating 500 samples/s in the same thread would cause the GUI to skip frames. The producer thread uses deadline-based sleeping (`time.perf_counter`) so the sample rate stays accurate regardless of render load.

**Why downsample for display?**
The ring buffer holds 2,000 samples (4 s × 500 Hz). Pushing all 2,000 points per channel per frame at 60 fps = 480,000 DearPyGui series updates/s. Decimating to ≤ 1,000 display points costs no perceptible visual quality at these frequencies and keeps the render loop well under 1 ms.

**Why cache filter coefficients?**
`scipy.signal.butter` recomputes IIR poles/zeros on every call. For a filter that only changes when the user picks a new one from the combo box, caching the SOS matrix in `_sos_cache` removes a redundant computation from the hot path.

---

## Channels

| # | Band | Dominant freq | Notes |
|---|------|---------------|-------|
| 0 | Alpha | 10 Hz + 12 Hz harmonic | Prominent during relaxed wakefulness |
| 1 | Beta  | 20 Hz + 25 Hz harmonic | Active thinking, motor control |
| 2 | Theta | 6 Hz + 4 Hz harmonic   | Drowsiness, memory encoding |
| 3 | Composite | mix of all three | Includes rare ±4.5 μV artifact spikes |

---

## Controls

| Control | Effect |
|---------|--------|
| **Pause / Resume** | Halts the producer thread (no new samples written) |
| **Clear Buffers** | Empties all ring-buffers; plots reset to empty |
| **DSP Filter** | Applies a Butterworth IIR or moving-average FIR to the display data |
| **Noise Level** | σ of the Gaussian noise injected into each channel |
| **Channel checkboxes** | Show / hide individual traces |

---

## DSP Filters

All IIR filters use a 4th-order Butterworth design applied via `scipy.signal.sosfilt` (numerically stable second-order sections).  The filter is applied to the **full-rate** buffer snapshot before decimation — this preserves correct frequency response and avoids aliasing artifacts in the display.

| Filter | Type | Cutoff(s) |
|--------|------|-----------|
| None | — | — |
| Low-pass 30 Hz | Butterworth IIR | 30 Hz |
| High-pass 1 Hz | Butterworth IIR | 1 Hz |
| Bandpass 8–30 Hz | Butterworth IIR | 8–30 Hz |
| Moving Avg 50 ms | FIR (rectangular) | window = 25 samples |

---

## Setup & Run

Requires **Python ≥ 3.11** and [uv](https://docs.astral.sh/uv/).

```bash
# 1. Install uv (if you haven't already)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Create virtual env and install dependencies
uv sync

# 3. Run
uv run main.py
```

To swap in a live data source, replace `_make_sample()` with your actual producer logic (e.g., reading from a BLE serial port) and keep the same `buf_lock` / `t_buf` / `ch_bufs` write pattern.

---

## Extending to a Real Data Source

The producer thread is intentionally isolated behind a single interface:

```python
with buf_lock:
    t_buf.append(t)
    for i, v in enumerate(sample):
        ch_bufs[i].append(v)
```

To plug in a real Bluetooth stream, replace `_make_sample()` with a BLE read (e.g., `bleak`) and write parsed channel values into the same buffers.  Nothing else in the codebase needs to change.
