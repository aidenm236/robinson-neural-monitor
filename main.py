#!/usr/bin/env python3
"""
main.py — Robinson Lab Neural Signal Monitor
============================================
Real-time multi-channel signal visualization built with DearPyGui.

Simulates four neural frequency bands (alpha, beta, theta, composite) as a
stand-in for live data from a wireless Bluetooth implant.  The architecture
mirrors the real pipeline: a background producer thread writes samples into
lock-protected ring-buffers; the main render loop reads snapshots, applies
optional DSP filtering, and pushes display-decimated series to the GUI.

Quick start (uv):
    uv sync
    uv run main.py

Author : Param
Lab    : Robinson Lab, Rice University
"""

import math
import random
import threading
import time
from collections import deque

import dearpygui.dearpygui as dpg
import numpy as np
from scipy import signal as dsp

# ── Tunable constants ──────────────────────────────────────────────────────────
SAMPLE_RATE    = 1000        # Hz  – simulated ADC sample rate
DISPLAY_WINDOW = 4.0        # s   – rolling time window shown in plots
BUFFER_SIZE    = int(SAMPLE_RATE * DISPLAY_WINDOW)
MAX_DISPLAY_PTS = 1000      # decimate to this many pts per channel for drawing

# ── Channel definitions ────────────────────────────────────────────────────────
CHANNELS = [
    {"name": "Alpha  (8–13 Hz)",  "color": [100, 200, 255, 255]},
    {"name": "Beta   (13–30 Hz)", "color": [100, 255, 150, 255]},
    {"name": "Theta  (4–8 Hz)",   "color": [255, 180,  80, 255]},
    {"name": "Composite",         "color": [220, 100, 255, 255]},
]
N_CH = len(CHANNELS)

FILTER_OPTIONS = [
    "None",
    "Low-pass  30 Hz",
    "High-pass  1 Hz",
    "Bandpass  8–30 Hz",
    "Moving Avg  50 ms",
]

# ── Shared ring-buffers ────────────────────────────────────────────────────────
buf_lock = threading.Lock()
t_buf    = deque(maxlen=BUFFER_SIZE)
ch_bufs  = [deque(maxlen=BUFFER_SIZE) for _ in range(N_CH)]

# ── Control state (written by GUI callbacks, read by producer + render loop) ──
ctrl_lock = threading.Lock()
ctrl = {
    "running": True,
    "filter":  "None",
    "noise":   0.3,
}

# ── Pre-computed Butterworth filter coefficients (cached on first use) ─────────
_sos_cache: dict[str, np.ndarray] = {}

def _get_sos(ftype: str) -> np.ndarray | None:
    """Return second-order-section coefficients for *ftype*, cached after first call."""
    if ftype in _sos_cache:
        return _sos_cache[ftype]
    fs = SAMPLE_RATE
    sos = None
    try:
        if   ftype == "Low-pass  30 Hz":
            sos = dsp.butter(4,  30,      btype="low",  fs=fs, output="sos")
        elif ftype == "High-pass  1 Hz":
            sos = dsp.butter(4,   1,      btype="high", fs=fs, output="sos")
        elif ftype == "Bandpass  8–30 Hz":
            sos = dsp.butter(4, [8, 30],  btype="band", fs=fs, output="sos")
    except Exception:
        pass
    if sos is not None:
        _sos_cache[ftype] = sos
    return sos


# ── Signal generation ──────────────────────────────────────────────────────────
def _make_sample(t: float, noise_σ: float) -> list[float]:
    """
    Synthesize one sample across all channels.

    Alpha / beta / theta each carry their dominant frequency plus a harmonic
    at reduced amplitude.  The composite mixes all three and occasionally
    injects a large-amplitude transient to mimic a real artifact.
    """
    n = lambda: random.gauss(0, noise_σ)

    alpha = (1.2 * math.sin(2 * math.pi * 10 * t)
           + 0.3 * math.sin(2 * math.pi * 12 * t) + n())

    beta  = (0.8 * math.sin(2 * math.pi * 20 * t)
           + 0.4 * math.sin(2 * math.pi * 25 * t) + n())

    theta = (1.5 * math.sin(2 * math.pi *  6 * t)
           + 0.5 * math.sin(2 * math.pi *  4 * t) + n())

    composite = 0.5 * alpha + 0.3 * beta + 0.4 * theta + n()
    if random.random() < 0.002:          # ~1 artifact per 1000 samples
        composite += random.choice([-4.5, 4.5])

    return [alpha, beta, theta, composite]


def _producer() -> None:
    """
    Background thread: generates data at SAMPLE_RATE Hz and appends to buffers.

    Uses a deadline-based sleep to maintain accurate timing even when the main
    thread is busy rendering.
    """
    t        = 0.0
    dt       = 1.0 / SAMPLE_RATE
    deadline = time.perf_counter()

    while True:
        with ctrl_lock:
            running = ctrl["running"]
            noise   = ctrl["noise"]

        if running:
            sample = _make_sample(t, noise)
            with buf_lock:
                t_buf.append(t)
                for i, v in enumerate(sample):
                    ch_bufs[i].append(v)
            t += dt

        deadline += dt
        slack = deadline - time.perf_counter()
        if slack > 0:
            time.sleep(slack)


# ── DSP ────────────────────────────────────────────────────────────────────────
def apply_filter(data: np.ndarray, ftype: str) -> np.ndarray:
    """Apply *ftype* DSP filter to *data*.  Returns unmodified array for 'None'."""
    if ftype == "None" or len(data) < 30:
        return data

    if ftype == "Moving Avg  50 ms":
        w = max(1, int(0.05 * SAMPLE_RATE))
        return np.convolve(data, np.ones(w) / w, mode="same")

    sos = _get_sos(ftype)
    if sos is None:
        return data
    return dsp.sosfilt(sos, data)


# ── GUI construction ───────────────────────────────────────────────────────────
def _build_theme() -> int:
    """Create and return a dark, oscilloscope-style global theme tag."""
    with dpg.theme() as theme:
        with dpg.theme_component(dpg.mvAll):
            # Background palette
            dpg.add_theme_color(dpg.mvThemeCol_WindowBg,       [11, 13, 22, 255])
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg,        [16, 19, 32, 255])
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg,        [26, 30, 50, 255])
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered, [36, 42, 68, 255])
            # Interactive elements
            dpg.add_theme_color(dpg.mvThemeCol_Button,         [42, 82, 158, 255])
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered,  [62, 112, 198, 255])
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive,   [82, 142, 228, 255])
            dpg.add_theme_color(dpg.mvThemeCol_SliderGrab,     [88, 158, 228, 255])
            dpg.add_theme_color(dpg.mvThemeCol_CheckMark,      [88, 198, 128, 255])
            dpg.add_theme_color(dpg.mvThemeCol_Header,         [42, 82, 158, 160])
            dpg.add_theme_color(dpg.mvThemeCol_HeaderHovered,  [62, 112, 198, 180])
            # Chrome
            dpg.add_theme_color(dpg.mvThemeCol_TitleBg,        [16, 20, 38, 255])
            dpg.add_theme_color(dpg.mvThemeCol_TitleBgActive,  [28, 48, 98, 255])
            dpg.add_theme_color(dpg.mvThemeCol_Separator,      [46, 56, 88, 255])
            dpg.add_theme_color(dpg.mvThemeCol_Text,           [212, 218, 232, 255])
            # Shape
            dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, 8)
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding,  5)
            dpg.add_theme_style(dpg.mvStyleVar_GrabRounding,   5)
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing,    8, 6)
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 14, 12)
    return theme


def _build_gui() -> list[str]:
    """
    Construct all DearPyGui windows and widgets.
    Returns a list of series tags (one per channel) for later data updates.
    """
    dpg.create_context()
    dpg.bind_theme(_build_theme())

    # ── Control panel ──────────────────────────────────────────────────────────
    with dpg.window(label="Controls", tag="ctrl_win",
                    pos=[10, 10], width=255, height=580, no_close=True):

        dpg.add_text("NEURAL MONITOR",         color=[100, 200, 255, 255])
        dpg.add_text("Robinson Lab · Rice Univ", color=[90, 110, 150, 255])
        dpg.add_separator()
        dpg.add_spacer(height=6)

        # ── Stream control ──
        def _toggle(sender, _app):
            with ctrl_lock:
                ctrl["running"] = not ctrl["running"]
                now = ctrl["running"]
            dpg.set_item_label(sender, "⏸  Pause" if now else "▶  Resume")

        dpg.add_button(label="⏸  Pause", tag="btn_play",
                       callback=_toggle, width=-1, height=36)

        def _clear(s, _):
            with buf_lock:
                t_buf.clear()
                for b in ch_bufs:
                    b.clear()

        dpg.add_button(label="🗑  Clear Buffers",
                       callback=_clear, width=-1, height=30)

        dpg.add_spacer(height=10)
        dpg.add_separator()

        # ── DSP filter ──
        dpg.add_text("DSP Filter", color=[155, 185, 225, 255])

        def _on_filter(_, app_data):
            with ctrl_lock:
                ctrl["filter"] = app_data

        dpg.add_combo(FILTER_OPTIONS, default_value="None",
                      callback=_on_filter, width=-1)

        dpg.add_spacer(height=10)

        # ── Noise level ──
        dpg.add_text("Noise Level", color=[155, 185, 225, 255])

        def _on_noise(_, app_data):
            with ctrl_lock:
                ctrl["noise"] = app_data

        dpg.add_slider_float(min_value=0.0, max_value=2.0,
                             default_value=0.3,
                             format="%.2f σ",
                             callback=_on_noise, width=-1)

        dpg.add_spacer(height=10)
        dpg.add_separator()

        # ── Channel visibility ──
        dpg.add_text("Channels", color=[155, 185, 225, 255])
        for i, ch in enumerate(CHANNELS):
            dpg.add_checkbox(label=ch["name"], default_value=True,
                             tag=f"vis_{i}")

        dpg.add_spacer(height=10)
        dpg.add_separator()

        # ── Live stats ──
        dpg.add_text("Statistics", color=[155, 185, 225, 255])
        dpg.add_text("Samples :  —", tag="stat_samples")
        dpg.add_text("Prod rate: — Hz", tag="stat_rate")
        dpg.add_text("Render  :  — fps", tag="stat_fps")

    # ── Plot window ────────────────────────────────────────────────────────────
    with dpg.window(label="Signal Monitor", tag="plot_win",
                    pos=[275, 10], width=1090, height=820, no_close=True):

        series_tags: list[str] = []

        for i, ch in enumerate(CHANNELS):
            with dpg.plot(label=ch["name"], height=190, width=-1,
                          tag=f"plt_{i}", no_title=False):

                dpg.add_plot_legend(location=dpg.mvPlot_Location_NorthEast,
                                    outside=False)

                dpg.add_plot_axis(dpg.mvXAxis, label="Time (s)", tag=f"xax_{i}")
                dpg.add_plot_axis(dpg.mvYAxis, label="μV",       tag=f"yax_{i}")

                stag = f"ser_{i}"
                dpg.add_line_series([], [], label=ch["name"],
                                    parent=f"yax_{i}", tag=stag)

                # Per-channel colour
                with dpg.theme() as stheme:
                    with dpg.theme_component(dpg.mvLineSeries):
                        dpg.add_theme_color(dpg.mvPlotCol_Line,
                                            ch["color"],
                                            category=dpg.mvThemeCat_Plots)
                dpg.bind_item_theme(stag, stheme)

                series_tags.append(stag)

    return series_tags


# ── Render loop ────────────────────────────────────────────────────────────────
def _run(series_tags: list[str]) -> None:
    """
    Main render loop.

    Each frame:
      1. Snapshot ring-buffers under lock (fast copy, minimal contention).
      2. Decimate to MAX_DISPLAY_PTS for drawing efficiency.
      3. Apply selected DSP filter.
      4. Push series data and advance x-axis window.
    """
    fps_t0, fps_frames = time.perf_counter(), 0

    while dpg.is_dearpygui_running():

        # ── 1. Snapshot ──
        with buf_lock:
            t_snap  = list(t_buf)
            ch_snap = [list(b) for b in ch_bufs]

        with ctrl_lock:
            filt = ctrl["filter"]

        n = len(t_snap)

        if n > 1:
            # ── 2. Decimate ──
            step  = max(1, n // MAX_DISPLAY_PTS)
            t_ds  = t_snap[::step]

            # ── 3 + 4. Filter → push ──
            for i in range(N_CH):
                visible = dpg.get_value(f"vis_{i}")
                ch_data = ch_snap[i]

                if visible and ch_data:
                    raw      = np.array(ch_data, dtype=np.float32)
                    filtered = apply_filter(raw, filt)
                    y_ds     = filtered[::step].tolist()
                    dpg.set_value(series_tags[i],
                                  [t_ds[:len(y_ds)], y_ds])
                else:
                    dpg.set_value(series_tags[i], [[], []])

            # ── Scroll x-axis ──
            x_max = t_snap[-1]
            x_min = max(0.0, x_max - DISPLAY_WINDOW)
            for i in range(N_CH):
                dpg.set_axis_limits(f"xax_{i}", x_min, x_max)

        # ── Stats readout (every 0.5 s) ──
        fps_frames += 1
        now = time.perf_counter()
        if now - fps_t0 >= 0.5:
            fps = fps_frames / (now - fps_t0)
            dpg.set_value("stat_samples", f"Samples :  {n:,}")
            dpg.set_value("stat_rate",    f"Prod rate: {SAMPLE_RATE} Hz")
            dpg.set_value("stat_fps",     f"Render  :  {fps:.1f} fps")
            fps_frames, fps_t0 = 0, now

        dpg.render_dearpygui_frame()

    dpg.destroy_context()


# ── Entry point ────────────────────────────────────────────────────────────────
def main() -> None:
    series_tags = _build_gui()

    dpg.create_viewport(
        title="Robinson Lab — Neural Signal Monitor",
        width=1390, height=860,
        min_width=900, min_height=600,
    )
    dpg.setup_dearpygui()
    dpg.show_viewport()

    # Spawn producer thread (daemon so it exits with the main process)
    threading.Thread(target=_producer, daemon=True).start()

    _run(series_tags)


if __name__ == "__main__":
    main()
