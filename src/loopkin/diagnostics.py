"""Diagnostics that decide whether a fitted kinetic result can be trusted.

Every analysis in LoopKin attaches a list of :class:`Diagnostic` objects;
reports always print them.  Levels: ``ok``, ``info``, ``warning``, ``fail``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .nonisothermal import ea_variation
from .stats import R_GAS, linfit


@dataclass
class Diagnostic:
    check: str
    level: str          # ok | info | warning | fail
    message: str
    value: Optional[float] = None

    def __str__(self):
        tag = {"ok": "OK", "info": "INFO", "warning": "WARNING", "fail": "FAIL"}[self.level]
        return f"[{tag}] {self.check}: {self.message}"


def to_frame(diags: Sequence[Diagnostic]) -> pd.DataFrame:
    return pd.DataFrame([d.__dict__ for d in diags])


# ---------------------------------------------------------------------------
def ea_dependence(df: pd.DataFrame, warn: float = 0.10, fail: float = 0.20,
                  method: Optional[str] = None) -> Diagnostic:
    """ICTAC rule: if E_alpha varies by more than ~10-20 % of its mean over
    alpha, the process is multi-step and a single Ea must not be reported
    without a warning."""
    method = method or df.attrs.get("method", "isoconversional")
    v = ea_variation(df)
    e = df["Ea_kJ_mol"].dropna()
    if not np.isfinite(v):
        return Diagnostic("Ea vs alpha", "info", f"{method}: not enough data to assess", v)
    rng = f"{e.min():.0f}-{e.max():.0f} kJ/mol"
    if v > fail:
        return Diagnostic("Ea vs alpha", "fail",
                          f"{method}: E_alpha varies by {v:.0%} ({rng}) - multi-step process; "
                          "a single model-fitted Ea is not meaningful", v)
    if v > warn:
        return Diagnostic("Ea vs alpha", "warning",
                          f"{method}: E_alpha varies by {v:.0%} ({rng}) - possible multi-step "
                          "kinetics; report Ea(alpha) alongside any single value", v)
    return Diagnostic("Ea vs alpha", "ok",
                      f"{method}: E_alpha roughly constant ({v:.0%} spread, {rng})", v)


def low_activation_energy(Ea_kJ: float, threshold: float = 25.0, label: str = "") -> Diagnostic:
    """Apparent Ea below ~25 kJ/mol is typical of gas-phase diffusion
    (D ~ T^1.75 gives ~5-15 kJ/mol), so the measured rate is probably
    mass-transfer limited rather than chemically controlled."""
    name = f"Low Ea{(' ' + label) if label else ''}"
    if not np.isfinite(Ea_kJ):
        return Diagnostic(name, "info", "Ea not available")
    if Ea_kJ < threshold:
        return Diagnostic(name, "warning",
                          f"apparent Ea = {Ea_kJ:.1f} kJ/mol < {threshold:g} kJ/mol: rate may be "
                          "controlled by mass transfer/diffusion, not chemistry", Ea_kJ)
    return Diagnostic(name, "ok", f"Ea = {Ea_kJ:.1f} kJ/mol is in the chemical-control range",
                      Ea_kJ)


def linearity(x, y, label: str = "fit", quantity: str = "slope", tol: float = 0.15) -> Diagnostic:
    """Split a linearised plot (e.g. Coats-Redfern, g(alpha) vs t) into two
    halves and compare their slopes.

    A correct model gives a straight line, so the slope (Ea or k) must not
    drift across the fitted range.  A drift larger than ``tol`` means the
    model shape does not describe the data - even when R2 is high.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    name = f"Linearity ({label})"
    if len(x) < 8:
        return Diagnostic(name, "info", "not enough points")
    order = np.argsort(x)
    x, y = x[order], y[order]
    h = len(x) // 2
    s1, s2 = linfit(x[:h], y[:h]).slope, linfit(x[h:], y[h:]).slope
    ref = abs(linfit(x, y).slope)
    drift = abs(s2 - s1) / ref if ref > 0 else np.nan
    if np.isfinite(drift) and drift > tol:
        return Diagnostic(name, "warning",
                          f"{quantity} differs by {drift:.0%} between the two halves of the fit: "
                          "curved plot, the model does not describe the data (R2 can still be "
                          "high)", drift)
    return Diagnostic(name, "ok", f"{quantity} stable across the fit (drift {drift:.0%})", drift)


def residual_pattern(dw: float, label: str = "fit", threshold: float = 1.0) -> Diagnostic:
    """Durbin-Watson << 2 means residuals are systematically structured.

    Reported as ``info``: with low-noise data any approximation error (e.g.
    the Coats-Redfern asymptotic expansion) gives DW << 2, so this statistic
    alone is not a reason to reject a model; :func:`linearity` is used for
    warnings."""
    if not np.isfinite(dw):
        return Diagnostic(f"Residuals ({label})", "info", "not enough points")
    lvl = "info" if dw < threshold else "ok"
    return Diagnostic(f"Residuals ({label})", lvl,
                      f"Durbin-Watson = {dw:.2f}" + (" (residuals correlated)" if dw < threshold
                                                      else ""), dw)


def final_conversion(conv_rate, peak_rate, assumed_mf: bool, tol: float = 0.02) -> Diagnostic:
    """Warn when alpha was normalised by the minimum mass of a run that had
    not finished reacting: alpha is then over-estimated and k biased high."""
    if not assumed_mf:
        return Diagnostic("Final mass Mf", "ok", "Mf supplied by the user / metadata")
    ratio = abs(conv_rate) / abs(peak_rate) if peak_rate else 0.0
    if ratio > tol:
        return Diagnostic("Final mass Mf", "warning",
                          f"Mf not supplied, so the minimum mass was used - but the run is still "
                          f"reacting at the end ({ratio:.0%} of peak rate). alpha is over-"
                          "estimated; supply Mf (e.g. from an air burn-off) for correct kinetics",
                          ratio)
    return Diagnostic("Final mass Mf", "info",
                      "Mf taken as the minimum mass; the run appears complete", ratio)


def model_ambiguity(codes: Sequence[str], label: str = "") -> Diagnostic:
    name = f"Model discrimination{(' ' + label) if label else ''}"
    if len(codes) > 1:
        return Diagnostic(name, "warning",
                          f"models {', '.join(codes)} fit equally well (dAIC < 2); the mechanism "
                          "cannot be decided from this run alone", len(codes))
    return Diagnostic(name, "ok", f"{codes[0]} is clearly preferred (next dAIC > 2)", 1)


def arrhenius_curvature(T_C: Sequence[float], k: Sequence[float], ratio: float = 0.6) -> Diagnostic:
    """Compare the apparent Ea of the low- and high-temperature halves.

    A marked drop of slope at high T is the classic sign of a shift from
    chemical control to diffusion/mass-transfer control.
    """
    T = np.asarray(T_C, dtype=float)
    k = np.asarray(k, dtype=float)
    order = np.argsort(T)
    T, k = T[order], k[order]
    if len(T) < 4:
        return Diagnostic("Arrhenius curvature", "info",
                          f"needs >= 4 temperatures (have {len(T)})")
    h = len(T) // 2
    lo = -linfit(1 / (T[: h + 1] + 273.15), np.log(k[: h + 1])).slope * R_GAS / 1000
    hi = -linfit(1 / (T[h:] + 273.15), np.log(k[h:])).slope * R_GAS / 1000
    r = hi / lo if lo > 0 else np.nan
    if np.isfinite(r) and r < ratio:
        return Diagnostic("Arrhenius curvature", "warning",
                          f"apparent Ea falls from {lo:.0f} (low T) to {hi:.0f} kJ/mol (high T): "
                          "possible transition to mass-transfer control at high temperature", r)
    return Diagnostic("Arrhenius curvature", "ok",
                      f"low-T Ea {lo:.0f} vs high-T Ea {hi:.0f} kJ/mol: no significant bending", r)


def invariance(metric_by_condition: Dict[float, float], condition: str = "sample mass",
               rel_tol: float = 0.10) -> Diagnostic:
    """Check that a rate metric does not depend on an experimental condition.

    In the kinetic regime the specific rate (e.g. max d(alpha)/dt, or
    1/t_50) must be independent of sample mass and purge-gas flow rate.  If
    it changes by more than ``rel_tol`` across conditions, heat/mass transfer
    is affecting the measurement.
    """
    vals = np.array(list(metric_by_condition.values()), dtype=float)
    conds = np.array(list(metric_by_condition.keys()), dtype=float)
    name = f"{condition.capitalize()} invariance"
    if len(vals) < 2:
        return Diagnostic(name, "info", f"run at >= 2 different {condition}s to test this")
    spread = (vals.max() - vals.min()) / np.mean(vals)
    trend = linfit(conds, vals).slope if len(vals) > 2 else (vals[-1] - vals[0]) / (
        conds[-1] - conds[0])
    direction = "decreases" if trend < 0 else "increases"
    if spread > rel_tol:
        return Diagnostic(name, "warning",
                          f"rate {direction} with {condition} (spread {spread:.0%} > "
                          f"{rel_tol:.0%}): heat/mass-transfer limitation likely; use smaller "
                          "samples / higher flow until the rate no longer changes", spread)
    return Diagnostic(name, "ok", f"rate independent of {condition} within {spread:.0%}", spread)


def diffusivity(T_C: float, D_ref: float = 2.0e-5, T_ref_K: float = 298.15,
                P_atm: float = 1.0) -> float:
    """Binary gas diffusivity (m2/s) scaled as T^1.75/P (Fuller).  The
    default D_ref is O2-N2 at 25 °C, 1 atm."""
    return D_ref * ((T_C + 273.15) / T_ref_K) ** 1.75 / P_atm


def bulk_mole_fraction(F_reactive: float, F_purge: float, y_feed: float = 0.209,
                       purge_mixing: float = 0.5) -> float:
    """Mole fraction of the reactive gas flowing across the crucible lip when
    a reactive stream is diluted by the balance purge (Hu et al. 2016, Eq. 3):
    y_b = y_feed F_r / (F_r + purge_mixing F_p)."""
    return y_feed * F_reactive / (F_reactive + purge_mixing * F_purge)


def stefan_tube_flux(T_C: float, y_bulk: float, y_surface: float, diffusion_length_mm: float,
                     D_ref: float = 2.0e-5, P_atm: float = 1.0) -> float:
    """Molar flux (mol m-2 s-1) of one gas through a stagnant second gas in a
    crucible treated as a Stefan tube (Hu et al. 2016, Eq. 2):

        N = (c D / L) ln[(1 - y_b) / (1 - y_s)]

    Positive = out of the crucible (gas released by the sample, y_s > y_b);
    negative = into it (gas consumed).
    """
    D = diffusivity(T_C, D_ref, P_atm=P_atm)
    c = P_atm * 101325 / (R_GAS * (T_C + 273.15))
    return c * D / (diffusion_length_mm / 1000) * np.log((1 - y_bulk) / (1 - y_surface))


def max_external_rate(T_C: float, *, y_bulk: float = 0.21, y_surface: float = 0.0,
                      pan_diameter_mm: float = 10.0, diffusion_length_mm: float = 4.0,
                      molar_mass: float = 32.0, D_ref: float = 2.0e-5,
                      P_atm: float = 1.0) -> float:
    """Largest possible rate of mass change (mg/min) supported by diffusion
    through the crucible (Stefan tube).  For O2 uptake (oxidation) use
    ``y_surface=0``; for O2 release (CLOU) use ``y_surface=P_eq/P``."""
    area = np.pi * (pan_diameter_mm / 2000) ** 2
    N = abs(stefan_tube_flux(T_C, y_bulk, y_surface, diffusion_length_mm, D_ref, P_atm))
    return N * area * molar_mass * 6e4          # mol/s * g/mol -> mg/min


def external_mass_transfer(rate_mg_min: float, T_C: float, *, molar_mass: float = 32.0,
                           y_bulk: float = 0.21, y_surface: float = 0.0,
                           stoich_mass_per_mol_gas: Optional[float] = None,
                           pan_diameter_mm: float = 10.0, diffusion_length_mm: float = 4.0,
                           D_ref: float = 2.0e-5, P_atm: float = 1.0,
                           warn: float = 0.1, fail: float = 0.5) -> Diagnostic:
    """Compare an observed mass-change rate with the maximum rate at which
    the gas can diffuse through the stagnant gas in the crucible.

    The limiting flux is the Stefan-tube flux of :func:`stefan_tube_flux`
    between the bed surface (mole fraction ``y_surface``: 0 for a gas that is
    consumed, P_eq/P for O2 released by a CLOU carrier) and the crucible lip
    (``y_bulk``, see :func:`bulk_mole_fraction`), with the distance from the
    bed to the lip as diffusion length (Hu et al. 2016, Applied Energy 161,
    92-100).  The observed rate is converted to a gas flow with
    ``stoich_mass_per_mol_gas`` (g of sample mass change per mol of gas;
    default = ``molar_mass``, i.e. the gas itself is the mass change).

    Ratio > ``warn``: external mass transfer affects the rate; > ``fail``:
    the rate is mostly mass-transfer controlled.  Not applicable to
    solid-solid steps (e.g. coal + CuO in one pan) where no gas has to cross
    the crucible.
    """
    per = stoich_mass_per_mol_gas or molar_mass
    m_max = max_external_rate(T_C, y_bulk=y_bulk, y_surface=y_surface,
                              pan_diameter_mm=pan_diameter_mm,
                              diffusion_length_mm=diffusion_length_mm, molar_mass=per,
                              D_ref=D_ref, P_atm=P_atm)
    r = abs(rate_mg_min) / m_max if m_max > 0 else np.inf
    msg = (f"observed rate is {r:.0%} of the diffusion limit through the crucible "
           f"({m_max:.3g} mg/min max at {T_C:.0f} °C)")
    if r > fail:
        return Diagnostic("External mass transfer", "fail", msg + ": rate is transport-controlled",
                          r)
    if r > warn:
        return Diagnostic("External mass transfer", "warning",
                          msg + ": transport affects the rate; use a shallower crucible or "
                          "smaller sample", r)
    return Diagnostic("External mass transfer", "ok", msg, r)


@dataclass
class ResistanceSplit:
    """Chemical vs external-transfer resistance from 1/rate vs 1/(1-X)."""

    k_chem: float          # 1/min, first-order chemical conductance (rate = k_chem (1-X))
    k_mt: float            # 1/min, transfer-limited maximum rate (in alpha units)
    ratio: float           # k_chem / k_mt (Hu et al. report k_i'/k_g = 5.0-7.4)
    mt_share_at_start: float  # fraction of total resistance due to transfer at X = 0
    r2: float
    diagnostic: Diagnostic


def resistance_split(conv, alpha_window=(0.05, 0.8), warn: float = 0.3,
                     fail: float = 0.7) -> ResistanceSplit:
    """Separate chemical and external mass-transfer resistances in series.

    For first-order intrinsic kinetics in series with a constant transfer
    conductance (Hu et al. 2016, Eqs. 4-9)::

        1/rate = 1/(k_chem (1-X)) + 1/k_mt

    so 1/rate vs 1/(1-X) is a straight line with slope 1/k_chem and
    intercept 1/k_mt.  A positive intercept is direct evidence of transport
    resistance; its share of the total resistance at the start of the step
    is k_chem/(k_chem + k_mt).  Only meaningful for gas-solid steps that are
    first order in the solid.
    """
    m = conv.window(*alpha_window) & (conv.rate > 0)
    if m.sum() < 5:
        raise ValueError("too few points with positive rate for a resistance split")
    lf = linfit(1 / (1 - conv.alpha[m]), 1 / conv.rate[m])
    if lf.slope <= 0:
        raise ValueError("1/rate does not increase with 1/(1-X): not first-order behaviour")
    k_chem = 1 / lf.slope
    if lf.intercept <= 0:
        d = Diagnostic("Resistance split", "ok",
                       "no detectable external transfer resistance (intercept <= 0)", 0.0)
        return ResistanceSplit(k_chem, np.inf, 0.0, 0.0, lf.r2, d)
    k_mt = 1 / lf.intercept
    share = k_chem / (k_chem + k_mt)
    msg = (f"external transfer causes {share:.0%} of the resistance at the start of the step "
           f"(k_chem/k_mt = {k_chem / k_mt:.2g}, R2 = {lf.r2:.3f})")
    level = "fail" if share > fail else "warning" if share > warn else "ok"
    if level != "ok":
        msg += ": apparent kinetics are distorted by mass transfer; correct for it or use a " \
               "shallower crucible / smaller sample"
    return ResistanceSplit(k_chem, k_mt, k_chem / k_mt, share, lf.r2,
                           Diagnostic("Resistance split", level, msg, share))


def summarise(diags: Sequence[Diagnostic]) -> str:
    worst = "ok"
    order = ["ok", "info", "warning", "fail"]
    for d in diags:
        if order.index(d.level) > order.index(worst):
            worst = d.level
    return worst


def print_diagnostics(diags: List[Diagnostic]) -> None:  # pragma: no cover
    for d in diags:
        print(d)
