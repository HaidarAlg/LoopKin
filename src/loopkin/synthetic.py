"""Synthetic TGA data generated from known kinetic parameters.

Used for testing and validation.  Each process is integrated exactly in
g-space: g(alpha) = integral A exp(-Ea/RT(t)) dt, then alpha = g^-1(...),
which avoids the singularities of f(alpha) at alpha = 0 for diffusion and
nucleation models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.integrate import cumulative_trapezoid

from .io import TGARun
from .models import get_model
from .stats import R_GAS


@dataclass
class Process:
    """One independent reaction contributing ``weight`` to the total alpha.

    ``A`` in 1/min, ``Ea`` in J/mol.  ``start_time`` (min) optionally delays
    the process (it cannot proceed before then).
    """

    model: str
    A: float
    Ea: float
    weight: float = 1.0
    start_time: float = 0.0


class TemperatureProgram:
    """Piecewise programme built from ramps and holds (°C, °C/min, min)."""

    def __init__(self, T_start: float = 30.0):
        self.T0 = T_start
        self._pts: List[Tuple[float, float]] = [(0.0, T_start)]

    def ramp(self, to_C: float, rate_C_min: float) -> "TemperatureProgram":
        t, T = self._pts[-1]
        self._pts.append((t + abs(to_C - T) / rate_C_min, to_C))
        return self

    def hold(self, minutes: float) -> "TemperatureProgram":
        t, T = self._pts[-1]
        self._pts.append((t + minutes, T))
        return self

    @property
    def duration(self) -> float:
        return self._pts[-1][0]

    def breakpoints(self):
        return np.array([p[0] for p in self._pts])

    def __call__(self, t):
        tp, Tp = zip(*self._pts)
        return np.interp(t, tp, Tp)

    def grid(self, dt: float) -> np.ndarray:
        """Time grid with spacing ``dt`` that includes every breakpoint."""
        t = np.arange(0.0, self.duration + dt / 2, dt)
        return np.unique(np.concatenate([t, self.breakpoints()]))


def conversion_curve(processes: Sequence[Process], t: np.ndarray, T_C: np.ndarray,
                     substeps: int = 20) -> np.ndarray:
    """Total alpha(t) for independent parallel processes (weights normalised)."""
    t = np.asarray(t, dtype=float)
    # integrate on a refined grid for accuracy, then sample back
    tf = np.unique(np.concatenate([np.linspace(t[i], t[i + 1], substeps, endpoint=False)
                                   for i in range(len(t) - 1)] + [t[-1:]]))
    Tf = np.interp(tf, t, T_C) + 273.15
    wsum = sum(p.weight for p in processes)
    alpha = np.zeros_like(tf)
    for p in processes:
        k = p.A * np.exp(-p.Ea / (R_GAS * Tf))
        k = np.where(tf >= p.start_time, k, 0.0)
        g = cumulative_trapezoid(k, tf, initial=0.0)
        alpha += p.weight / wsum * get_model(p.model).g_inv(g)
    return np.interp(t, tf, alpha)


def simulate(processes: Sequence[Process], program: TemperatureProgram, *, dt: float = 0.01,
             m0: float = 10.0, delta_m: float = 5.0, noise: float = 0.0,
             T_noise: float = 0.0, seed: Optional[int] = None, name: str = "synthetic",
             metadata: Optional[dict] = None) -> TGARun:
    """Simulate a mass-loss TGA run: m = m0 - delta_m * alpha (+ noise, mg)."""
    rng = np.random.default_rng(seed)
    t = program.grid(dt)
    T = program(t)
    alpha = conversion_curve(processes, t, T)
    m = m0 - delta_m * alpha + rng.normal(0, noise, len(t)) if noise else m0 - delta_m * alpha
    T_meas = T + rng.normal(0, T_noise, len(t)) if T_noise else T
    meta = {"synthetic": True, "processes": [p.__dict__ for p in processes]}
    meta.update(metadata or {})
    return TGARun(t, T_meas, m, "mg", None, meta, name)


def isothermal_run(model: str, k: float, T_C: float, duration: float, *, dt: float = 0.05,
                   m0: float = 10.0, delta_m: float = 5.0, noise: float = 0.0,
                   seed: Optional[int] = None) -> TGARun:
    """Ideal isothermal run with rate constant ``k`` (1/min) from t = 0."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration + dt / 2, dt)
    a = get_model(model).g_inv(k * t)
    m = m0 - delta_m * a + (rng.normal(0, noise, len(t)) if noise else 0)
    return TGARun(t, np.full_like(t, T_C), m, "mg", None,
                  {"synthetic": True, "model": model, "k": k}, f"{model}_{T_C:g}C")


def heating_rate_series(processes: Sequence[Process], betas: Sequence[float],
                        T_start: float = 100.0, T_end: float = 900.0, noise: float = 0.0,
                        seed: Optional[int] = None, points: int = 3000) -> List[TGARun]:
    """Linear-heating runs at several heating rates (for isoconversional tests)."""
    runs = []
    for i, b in enumerate(betas):
        prog = TemperatureProgram(T_start).ramp(T_end, b)
        runs.append(simulate(processes, prog, dt=prog.duration / points, noise=noise,
                             seed=None if seed is None else seed + i,
                             name=f"beta_{b:g}", metadata={"heating_rate_K_min": b}))
    return runs


# ---------------------------------------------------------------------------
# chemical-looping specific generators
# ---------------------------------------------------------------------------
def clc_run(T_iso: float, *, stage1=("F1", 6.2e8, 119.82e3, 0.06),
            stage2=("F1", 7.5e8, 150e3, 0.13),
            stage3=("R3", 7.84e9, 234.28e3, 0.81),
            hold_min: float = 60.0, beta: float = 500.0, m0: float = 20.0,
            mass_loss_mg: float = 1.2, noise: float = 0.0, seed: Optional[int] = None,
            dt: float = 0.005) -> TGARun:
    """A three-stage chemical-looping combustion run shaped like Güleç (2024).

    Programme: 30 -> 110 °C at 50 °C/min, 5 min drying hold, ``beta`` °C/min
    to ``T_iso``, isothermal hold.  Each stage is (model, A [1/min],
    Ea [J/mol], weight).  Defaults (phi = 1.0 of the paper):

    * stage 1 - volatiles + CuO: first order, Ea = 119.82 kJ/mol (Table 3),
      A chosen so that the stage peaks at ~520 °C, inside the observed
      450-580 °C window at 500 °C/min;
    * stage 2 - first order, Ea = 150 kJ/mol, peaking near 700 °C so it is
      essentially complete at the isothermal onset (in the paper stage 2 runs
      from ~580 °C up to the hold temperature);
    * stage 3 - fixed carbon + O2 from CuO: contracting sphere R3 with
      Ea = 234.28 kJ/mol and k0 = 7.84e9 1/min (Table 4).
    """
    prog = (TemperatureProgram(30.0).ramp(110.0, 50.0).hold(5.0)
            .ramp(T_iso, beta).hold(hold_min))
    procs = [Process(*s) for s in (stage1, stage2, stage3)]
    # only resample densely where it matters: fine grid in the ramp
    t_ramp_end = prog.breakpoints()[3]
    t = np.unique(np.concatenate([np.arange(0, t_ramp_end, dt),
                                  np.arange(t_ramp_end, prog.duration + 0.01, 0.01),
                                  prog.breakpoints()]))
    T = prog(t)
    rng = np.random.default_rng(seed)
    alpha = conversion_curve(procs, t, T, substeps=10)
    m = m0 - mass_loss_mg * alpha
    if noise:
        m = m + rng.normal(0, noise, len(t))
    return TGARun(t, T, m, "mg", None,
                  {"synthetic": True, "T_iso_C": T_iso, "heating_rate_K_min": beta,
                   "mf_mg": m0 - mass_loss_mg,
                   "processes": [p.__dict__ for p in procs]}, f"clc_{T_iso:g}C")


def redox_cycles(n_cycles: int = 10, *, m_ox: float = 10.0, capacity: float = 0.1006,
                 fade_per_cycle: float = 0.01, k_red: float = 1.5, k_ox: float = 3.0,
                 rate_fade: float = 0.02, red_min: float = 6.0, ox_min: float = 6.0,
                 purge_min: float = 2.0, dt: float = 0.02, noise: float = 0.0,
                 T_C: float = 900.0, seed: Optional[int] = None) -> TGARun:
    """Isothermal multi-cycle redox run with gradual capacity and rate fade.

    Each cycle: reduction (F1, k_red) -> N2 purge -> oxidation (F1, k_ox) ->
    N2 purge.  The default capacity is CuO/Cu2O.  The gas column is filled
    ("fuel", "N2", "air").
    """
    rng = np.random.default_rng(seed)
    ts, ms, gs = [], [], []
    t0, m = 0.0, m_ox
    for c in range(n_cycles):
        cap = capacity * (1 - fade_per_cycle) ** c
        kr, ko = k_red * (1 - rate_fade) ** c, k_ox * (1 - rate_fade) ** c
        m_top = m_ox
        for dur, gas, fn in (
                (red_min, "fuel", lambda tt: m_top - cap * m_ox * (1 - np.exp(-kr * tt))),
                (purge_min, "N2", None),
                (ox_min, "air", None),
                (purge_min, "N2", None)):
            tt = np.arange(0, dur, dt)
            if gas == "fuel":
                seg = fn(tt)
            elif gas == "air":
                m_low = m
                seg = m_low + (m_ox - m_low) * (1 - np.exp(-ko * tt))
            else:
                seg = np.full_like(tt, m)
            ts.append(t0 + tt)
            ms.append(seg)
            gs.append(np.full(len(tt), gas, dtype=object))
            t0 += dur
            m = float(seg[-1])
    t = np.concatenate(ts)
    mass = np.concatenate(ms)
    if noise:
        mass = mass + rng.normal(0, noise, len(t))
    return TGARun(t, np.full_like(t, T_C), mass, "mg", np.concatenate(gs),
                  {"synthetic": True, "capacity": capacity, "fade_per_cycle": fade_per_cycle},
                  "redox_cycles")


def transfer_limited_run(k_chem: float, k_mt: float, *, T_C: float = 900.0, m0: float = 10.0,
                         delta_m: float = 0.6, duration: Optional[float] = None,
                         n: int = 2000, noise: float = 0.0,
                         seed: Optional[int] = None) -> TGARun:
    """Isothermal first-order step in series with external mass transfer:
    dX/dt = 1 / (1/(k_chem (1-X)) + 1/k_mt), integrated exactly via
    t(X) = -ln(1-X)/k_chem + X/k_mt (rates in 1/min)."""
    X = np.linspace(0, 0.999, 20000)
    tX = -np.log(1 - X) / k_chem + X / k_mt
    duration = duration or float(tX[-1])
    t = np.linspace(0, duration, n)
    a = np.interp(t, tX, X)
    rng = np.random.default_rng(seed)
    m = m0 - delta_m * a + (rng.normal(0, noise, n) if noise else 0)
    return TGARun(t, np.full(n, T_C), m, "mg", None,
                  {"synthetic": True, "k_chem": k_chem, "k_mt": k_mt}, "transfer_limited")
