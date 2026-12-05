"""Multi-cycle redox runs: split into reduction/oxidation steps and track the
oxygen carrier's performance from cycle to cycle."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from .clean import derivative
from .io import TGARun
from .stats import linfit


@dataclass
class RedoxStep:
    kind: str        # "reduction" | "oxidation"
    cycle: int       # 1-based
    start: int
    stop: int        # exclusive
    gas: Optional[str] = None


def split_redox(run: TGARun, *, use_gas: bool = True, threshold: float = 0.05,
                min_points: int = 5, smooth_window: Optional[int] = None) -> List[RedoxStep]:
    """Split a multi-cycle run into reduction and oxidation steps.

    If the run has a gas column and ``use_gas`` is true, each contiguous
    block of one gas is a step, classified by the sign of its net mass
    change (blocks with negligible change, e.g. inert purges, are skipped).
    Otherwise steps are contiguous regions where |dm/dt| exceeds
    ``threshold`` x its maximum, classified by the sign of dm/dt.
    """
    m_span = float(np.ptp(run.mass)) or 1.0
    if use_gas and run.gas is not None:
        g = np.asarray(run.gas).astype(str)
        edges = np.flatnonzero(g[1:] != g[:-1]) + 1
        bounds = np.concatenate([[0], edges, [len(run)]])
        raw = []
        for s, e in zip(bounds[:-1], bounds[1:]):
            if e - s < min_points:
                continue
            dm = run.mass[e - 1] - run.mass[s]
            if abs(dm) < threshold * m_span:
                continue
            raw.append(("reduction" if dm < 0 else "oxidation", s, e, g[s]))
    else:
        dmdt = derivative(run.time, run.mass, smooth_window)
        thr = threshold * np.max(np.abs(dmdt))
        sign = np.where(dmdt < -thr, -1, np.where(dmdt > thr, 1, 0))
        edges = np.flatnonzero(np.diff(sign)) + 1
        bounds = np.concatenate([[0], edges, [len(run)]])
        raw = []
        for s, e in zip(bounds[:-1], bounds[1:]):
            if sign[s] == 0 or e - s < min_points:
                continue
            kind = "reduction" if sign[s] < 0 else "oxidation"
            if raw and raw[-1][0] == kind and s - raw[-1][2] < min_points * 4:
                raw[-1] = (kind, raw[-1][1], e, None)       # merge fragments
            else:
                raw.append((kind, s, e, None))
    steps: List[RedoxStep] = []
    cycle = 0
    for kind, s, e, gas in raw:
        if kind == "reduction":
            cycle += 1          # a cycle = reduction followed by re-oxidation
        steps.append(RedoxStep(kind, max(cycle, 1), int(s), int(e), gas))
    return steps


def cycle_performance(run: TGARun, steps: List[RedoxStep],
                      m_ox_ref: Optional[float] = None,
                      theoretical_capacity: Optional[float] = None) -> pd.DataFrame:
    """Per-step performance metrics.

    Columns: cycle, step, mass change, oxygen transport capacity
    R_OC = |dm| / m_ox (m_ox = mass at the start of the reduction, or
    ``m_ox_ref``), utilisation vs ``theoretical_capacity``, max normalised
    rate (%/min of m_ox), and times to 50 % / 90 % of the step's conversion.
    """
    rows = []
    for st in steps:
        sl = slice(st.start, st.stop)
        t, m = run.time[sl], run.mass[sl]
        m_ox = m_ox_ref if m_ox_ref is not None else (m[0] if st.kind == "reduction" else m[-1])
        dm = m[-1] - m[0]
        x = (m - m[0]) / dm if dm != 0 else np.zeros_like(m)
        x = np.maximum.accumulate(np.clip(x, 0, 1))
        rate = derivative(t, m) / m_ox * 100
        r_oc = abs(dm) / m_ox
        row = {
            "cycle": st.cycle, "step": st.kind, "gas": st.gas,
            "t_start_min": t[0], "duration_min": t[-1] - t[0],
            "mass_change": dm, "R_OC": r_oc,
            "max_rate_pct_min": float(np.max(np.abs(rate))),
            "t50_min": _t_at(t, x, 0.5), "t90_min": _t_at(t, x, 0.9),
        }
        if theoretical_capacity:
            row["utilisation"] = r_oc / theoretical_capacity
        rows.append(row)
    return pd.DataFrame(rows)


def _t_at(t, x, level):
    i = np.flatnonzero(x >= level)
    return float(t[i[0]] - t[0]) if len(i) else np.nan


@dataclass
class CycleTrend:
    metric: str
    step: str
    slope_per_cycle: float
    slope_ci: tuple
    first: float
    last: float
    retention: float          # last / first

    def __str__(self):
        lo, hi = self.slope_ci
        return (f"{self.step} {self.metric}: {self.first:.4g} -> {self.last:.4g} "
                f"({self.retention:.0%} retained), slope {self.slope_per_cycle:+.3g}/cycle "
                f"(95% CI {lo:+.3g} to {hi:+.3g})")


def cycle_trend(perf: pd.DataFrame, metric: str = "R_OC", step: str = "reduction") -> CycleTrend:
    """Linear trend of a metric over cycles (e.g. capacity fade)."""
    d = perf[perf["step"] == step].sort_values("cycle")
    if len(d) < 2:
        raise ValueError("need at least two cycles for a trend")
    y = d[metric].to_numpy(dtype=float)
    lf = linfit(d["cycle"].to_numpy(dtype=float), y)
    ci = lf.ci("slope") if len(d) > 2 else (np.nan, np.nan)
    return CycleTrend(metric, step, lf.slope, ci, float(y[0]), float(y[-1]),
                      float(y[-1] / y[0]) if y[0] else np.nan)
