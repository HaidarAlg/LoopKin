"""Segmenting runs into temperature-programme segments and kinetic stages.

A chemical-looping combustion run (e.g. Güleç 2024) typically looks like:
drying hold -> fast ramp (non-isothermal: stage 1 volatiles + CuO, stage 2
fixed carbon + O2 from CuO) -> isothermal hold (stage 3).  Stage boundaries in
the non-isothermal part are placed at the minima of the conversion rate
between successive DTG peaks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .clean import derivative
from .conversion import Conversion
from .io import TGARun


@dataclass
class Segment:
    start: int
    stop: int           # exclusive
    kind: str           # "isothermal" | "ramp"
    mean_rate: float    # °C/min
    T_start: float
    T_end: float

    @property
    def slice(self):
        return slice(self.start, self.stop)


@dataclass
class Stage:
    """A kinetic stage of a run (index range into the run / conversion)."""

    name: str
    kind: str            # "non-isothermal" | "isothermal"
    start: int
    stop: int            # exclusive
    T_range: Tuple[float, float]
    alpha_range: Tuple[float, float]
    peak_rate: float     # max d(alpha)/dt in the stage, 1/min
    T_peak: float

    @property
    def mask_slice(self):
        return slice(self.start, self.stop)

    def mask(self, n: int) -> np.ndarray:
        m = np.zeros(n, dtype=bool)
        m[self.start:self.stop] = True
        return m


def temperature_segments(run: TGARun, iso_tol: float = 2.0, min_duration: float = 0.5,
                         window: Optional[int] = None) -> List[Segment]:
    """Split a run into isothermal and ramp segments.

    A point is isothermal when |dT/dt| < ``iso_tol`` °C/min.  Segments
    shorter than ``min_duration`` minutes are merged into their neighbours.
    """
    dTdt = derivative(run.time, run.temperature, window)
    iso = np.abs(dTdt) < iso_tol
    # run-length encode
    edges = np.flatnonzero(np.diff(iso.astype(int))) + 1
    bounds = np.concatenate([[0], edges, [len(run)]])
    raw = [(bounds[i], bounds[i + 1], bool(iso[bounds[i]])) for i in range(len(bounds) - 1)]
    # merge short pieces into previous segment
    merged: List[list] = []
    for s, e, is_iso in raw:
        dur = run.time[e - 1] - run.time[s]
        if merged and (dur < min_duration or merged[-1][2] == is_iso):
            merged[-1][1] = e
        else:
            merged.append([s, e, is_iso])
    out = []
    for s, e, is_iso in merged:
        dt = run.time[e - 1] - run.time[s]
        rate = (run.temperature[e - 1] - run.temperature[s]) / dt if dt > 0 else 0.0
        out.append(Segment(s, e, "isothermal" if is_iso else "ramp", rate,
                           float(run.temperature[s]), float(run.temperature[e - 1])))
    return out


def isothermal_onset(run: TGARun, iso_tol: float = 2.0, min_duration: float = 1.0,
                     T_band: float = 5.0) -> Optional[int]:
    """Index where the final (highest-temperature) isothermal hold begins.

    The hold is the hottest isothermal segment lasting at least
    ``min_duration`` min; its temperature is the median over the segment (not
    the run maximum, which a furnace overshoot can push well above the set
    point).  The onset is the first point, after the last point more than
    ``T_band`` °C below the hold temperature, that is within the band - so
    an overshoot or a slow final approach does not delay it.
    """
    segs = temperature_segments(run, iso_tol, min_duration=0.2)
    holds = [s for s in segs if s.kind == "isothermal"
             and run.time[s.stop - 1] - run.time[s.start] >= min_duration]
    if not holds:
        return None
    hold = max(holds, key=lambda s: np.median(run.temperature[s.slice]))
    T_hold = float(np.median(run.temperature[hold.slice]))
    T = run.temperature[:hold.stop]
    below = np.flatnonzero(T < T_hold - T_band)
    if len(below) == 0:
        return int(hold.start) if hold.start > 0 else 0
    i = int(below[-1]) + 1
    return min(i, int(hold.start))


def kinetic_start(run: TGARun, iso_tol: float = 2.0, T_margin: float = 100.0) -> int:
    """Index where the kinetic analysis should begin.

    Skips an initial low-temperature hold (e.g. drying at 110 °C) that ends
    well below the final temperature.
    """
    segs = temperature_segments(run, iso_tol)
    Tmax = run.temperature.max()
    start = 0
    for s in segs:
        if s.kind == "isothermal" and s.T_end < Tmax - T_margin:
            start = s.stop
        elif s.kind == "ramp":
            if s.T_end > Tmax - T_margin:
                break
    return start


def detect_stages(run: TGARun, conv: Conversion, *, min_prominence: float = 0.02,
                  iso_tol: float = 2.0, start: Optional[int] = None, smooth_C: float = 8.0,
                  min_separation_C: float = 40.0, min_delta_alpha: float = 0.005,
                  bounds_C: Optional[Sequence[float]] = None) -> List[Stage]:
    """Detect kinetic stages from DTG peaks and the isothermal onset.

    In the non-isothermal part, d(alpha)/dT is computed on a uniform 1 °C grid
    with Gaussian smoothing of ``smooth_C`` °C (robust to noise and to the
    sampling rate).  Peaks closer than ``min_separation_C`` or with prominence
    below ``min_prominence`` x the largest peak are ignored; stage boundaries
    are the DTG minima between successive peaks.  A rate still rising at the
    isothermal onset counts as a peak (stage 2 of CLC typically peaks there).

    Parameters
    ----------
    start : first index to consider (default: after any drying hold).
    min_delta_alpha : stages with smaller conversion are merged into the next.
    bounds_C : fixed stage boundaries in °C within the ramp (e.g. ``[580]`` as in
        Güleç 2024), replacing automatic peak detection.
    """
    n = len(conv.alpha)
    i0 = kinetic_start(run, iso_tol) if start is None else start
    i_iso = isothermal_onset(run, iso_tol)
    i_end = i_iso if i_iso is not None and i_iso > i0 else n

    boundaries = [i0]
    T = np.maximum.accumulate(conv.temperature[i0:i_end])
    a = conv.alpha[i0:i_end]
    if bounds_C is not None:
        for Tb in sorted(bounds_C):
            if len(T) and T[0] < Tb < T[-1]:
                boundaries.append(i0 + int(np.searchsorted(T, Tb)))
    elif len(T) > 5 and T[-1] - T[0] > 3 * smooth_C:
        Tg = np.arange(T[0], T[-1], 1.0)
        keep = np.concatenate([[True], np.diff(T) > 0])
        ag = gaussian_filter1d(np.interp(Tg, T[keep], a[keep]), smooth_C, mode="nearest")
        dadT = np.gradient(ag, Tg)
        if np.max(dadT) > 0:
            padded = np.concatenate([[0.0], dadT, [0.0]])
            peaks, _ = find_peaks(padded, prominence=min_prominence * float(np.max(dadT)),
                                  distance=max(1, int(min_separation_C)))
            peaks = np.clip(peaks - 1, 0, len(dadT) - 1)
            for p1, p2 in zip(peaks[:-1], peaks[1:]):
                Tb = Tg[p1 + int(np.argmin(dadT[p1:p2 + 1]))]
                boundaries.append(i0 + int(np.searchsorted(T, Tb)))
    boundaries.append(i_end)
    boundaries = sorted(set(boundaries))
    # merge stages with negligible conversion into their successor
    merged = [boundaries[0]]
    for b in boundaries[1:-1]:
        if conv.alpha[min(b, n - 1)] - conv.alpha[merged[-1]] >= min_delta_alpha:
            merged.append(b)
    merged.append(boundaries[-1])

    rate = conv.rate
    stages: List[Stage] = []
    for s_, e in zip(merged[:-1], merged[1:]):
        if e - s_ < 3:
            continue
        stages.append(_make_stage(f"Stage {len(stages) + 1}", "non-isothermal", s_, e, conv, rate))
    if i_iso is not None and i_iso < n - 3:
        stages.append(_make_stage(f"Stage {len(stages) + 1}", "isothermal", i_iso, n, conv, rate))
    return stages


def _make_stage(name, kind, s, e, conv: Conversion, rate) -> Stage:
    j = s + int(np.argmax(rate[s:e]))
    return Stage(name, kind, s, e, (float(conv.temperature[s]), float(conv.temperature[e - 1])),
                 (float(conv.alpha[s]), float(conv.alpha[e - 1])), float(rate[j]),
                 float(conv.temperature[j]))


def stages_table(stages: List[Stage]):
    """Stages as a pandas DataFrame (like Table 2 of Güleç 2024)."""
    import pandas as pd
    return pd.DataFrame([{
        "stage": s.name, "kind": s.kind,
        "T_start_C": s.T_range[0], "T_end_C": s.T_range[1],
        "alpha_start": s.alpha_range[0], "alpha_end": s.alpha_range[1],
        "delta_alpha": s.alpha_range[1] - s.alpha_range[0],
        "max_rate_per_min": s.peak_rate, "T_at_max_rate_C": s.T_peak,
    } for s in stages])
