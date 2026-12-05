"""Cleaning TGA signals: blank/buoyancy correction, smoothing, derivatives."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import savgol_filter

from .io import TGARun


def subtract_blank(run: TGARun, blank: TGARun, on: str = "temperature") -> TGARun:
    """Subtract an empty-crucible (blank) run to remove buoyancy and drift.

    The blank mass change (relative to its first point) is interpolated onto
    the sample run, either against temperature (default, appropriate for the
    same temperature programme) or time.
    """
    if on not in ("temperature", "time"):
        raise ValueError("on must be 'temperature' or 'time'")
    bx = blank.temperature if on == "temperature" else blank.time
    x = run.temperature if on == "temperature" else run.time
    drift = blank.mass - blank.mass[0]
    order = np.argsort(bx)
    correction = np.interp(x, bx[order], drift[order])
    out = run.slice(0, len(run), run.name)
    out.mass = run.mass - correction
    out.metadata["blank_corrected"] = blank.name
    return out


def correct_buoyancy_linear(run: TGARun, slope_per_C: float,
                            T_ref: Optional[float] = None) -> TGARun:
    """Apply a linear buoyancy correction ``m += slope * (T - T_ref)``.

    ``slope_per_C`` is the *apparent* mass change per degree observed on a
    blank (mg/°C, usually positive: apparent gain on heating), so it is
    subtracted.
    """
    T_ref = run.temperature[0] if T_ref is None else T_ref
    out = run.slice(0, len(run), run.name)
    out.mass = run.mass - slope_per_C * (run.temperature - T_ref)
    out.metadata["buoyancy_slope_per_C"] = slope_per_C
    return out


def resample(run: TGARun, dt_min: Optional[float] = None, n: Optional[int] = None) -> TGARun:
    """Interpolate onto a uniform time grid (needed for Savitzky-Golay)."""
    t0, t1 = run.time[0], run.time[-1]
    if n is None:
        if dt_min is None:
            dt_min = float(np.median(np.diff(run.time)))
        n = int(round((t1 - t0) / dt_min)) + 1
    t = np.linspace(t0, t1, n)
    out = run.slice(0, len(run), run.name)
    out.time = t
    out.temperature = np.interp(t, run.time, run.temperature)
    out.mass = np.interp(t, run.time, run.mass)
    if run.gas is not None:
        idx = np.clip(np.searchsorted(run.time, t, side="right") - 1, 0, len(run) - 1)
        out.gas = run.gas[idx]
    return out


def _odd(n: int) -> int:
    return n if n % 2 else n + 1


def smooth(y: np.ndarray, window: Optional[int] = None, polyorder: int = 2) -> np.ndarray:
    """Savitzky-Golay smoothing (default: light, 7-point window).

    Increase ``window`` for noisy data; keep it well below the number of points
    in the narrowest stage (a 500 °C/min ramp may give only ~20 points per stage).
    """
    y = np.asarray(y, dtype=float)
    if window is None:
        window = 7
    window = _odd(min(window, len(y) - (1 - len(y) % 2)))
    if window <= polyorder:
        return y.copy()
    return savgol_filter(y, window, polyorder)


def derivative(x: np.ndarray, y: np.ndarray, window: Optional[int] = None,
               polyorder: int = 2) -> np.ndarray:
    """Smoothed derivative dy/dx.

    Savitzky-Golay assumes uniform spacing, so strongly non-uniform data (e.g.
    dense sampling in a fast ramp, sparse in a hold) are interpolated onto a
    uniform grid, differentiated there and mapped back.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    dx = np.diff(x)
    if len(x) > 10 and dx.min() > 0 and dx.max() / dx.min() > 1.5:
        h = float(max(dx.min(), np.percentile(dx, 10)))
        n = int(np.ceil((x[-1] - x[0]) / h)) + 1
        if n <= 50 * len(x) and n <= 2_000_000:
            xu = np.linspace(x[0], x[-1], n)
            w = None if window is None else max(7, int(window * h / float(np.median(dx))))
            du = np.gradient(smooth(np.interp(xu, x, y), w, polyorder), xu)
            return np.interp(x, xu, du)
    ys = smooth(y, window, polyorder)
    return np.gradient(ys, x)


def clean(run: TGARun, *, blank: Optional[TGARun] = None, smooth_window: Optional[int] = None,
          dt_min: Optional[float] = None, drop_before_min: Optional[float] = None) -> TGARun:
    """Convenience: optional blank subtraction, trimming, resampling, smoothing."""
    out = subtract_blank(run, blank) if blank is not None else run
    if drop_before_min is not None:
        i0 = int(np.searchsorted(out.time, drop_before_min))
        out = out.slice(i0, len(out), out.name)
    out = resample(out, dt_min=dt_min)
    out.mass = smooth(out.mass, smooth_window)
    out.metadata["cleaned"] = True
    return out
