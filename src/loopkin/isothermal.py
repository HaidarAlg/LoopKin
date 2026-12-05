"""Isothermal model fitting, Arrhenius analysis and JMAK (Avrami) analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .conversion import Conversion
from .models import DEFAULT_MODELS, KineticModel, get_model
from .stats import R_GAS, LinFit, aic, durbin_watson, linfit, thin


# ---------------------------------------------------------------------------
# model fitting g(alpha) = k t
# ---------------------------------------------------------------------------
@dataclass
class ModelFit:
    model: KineticModel
    k: float                 # 1/min
    k_se: float
    r2_linear: float         # R2 of g(alpha) vs t (the classical criterion)
    dw: float                # Durbin-Watson of the linear fit residuals
    k_alpha: float           # k from the alpha-space fit
    t0: float                # induction offset of the alpha-space fit, min
    rss_alpha: float
    aic: float
    n: int
    linear: LinFit = field(repr=False, default=None)

    def predict_alpha(self, t):
        return self.model.g_inv(self.k_alpha * (np.asarray(t) - self.t0))


@dataclass
class ModelRanking:
    fits: List[ModelFit]
    alpha_window: Tuple[float, float]

    @property
    def best(self) -> ModelFit:
        return min(self.fits, key=lambda f: f.aic)

    @property
    def best_linear(self) -> ModelFit:
        return max(self.fits, key=lambda f: f.r2_linear)

    def indistinguishable(self, delta_aic: float = 2.0) -> List[str]:
        """Models whose AIC is within ``delta_aic`` of the best one."""
        b = self.best.aic
        return [f.model.code for f in sorted(self.fits, key=lambda f: f.aic)
                if f.aic - b <= delta_aic]

    def table(self) -> pd.DataFrame:
        b = self.best.aic
        rows = [{
            "model": f.model.code, "mechanism": f.model.name,
            "k_per_min": f.k, "k_se": f.k_se, "R2_g_vs_t": f.r2_linear,
            "durbin_watson": f.dw, "k_alpha_fit": f.k_alpha, "t0_min": f.t0,
            "RSS_alpha": f.rss_alpha, "AIC": f.aic, "dAIC": f.aic - b,
        } for f in self.fits]
        return pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)


def fit_model(conv: Conversion, model, alpha_window=(0.05, 0.95),
              t_ref: Optional[float] = None) -> ModelFit:
    """Fit one model to an isothermal conversion curve.

    Two fits are done: the classical straight line g(alpha) = k t + c (k and
    its standard error, R2, Durbin-Watson) and a nonlinear fit of
    alpha(t) = g^-1(k (t - t0)) in alpha space, whose residuals are comparable
    between models (used for the AIC ranking).
    """
    model = get_model(model) if isinstance(model, str) else model
    t_ref = conv.time[0] if t_ref is None else t_ref
    mask = conv.window(*alpha_window)
    if mask.sum() < 5:
        raise ValueError(f"fewer than 5 points in alpha window {alpha_window}")
    idx = np.flatnonzero(mask)
    idx = idx[thin(len(idx))]
    t = conv.time[idx] - t_ref
    a = conv.alpha[idx]
    g = model.g(a)
    lf = linfit(t, g)
    k0 = lf.slope if lf.slope > 0 else 1e-6
    t00 = -lf.intercept / k0 if lf.slope > 0 else 0.0

    def resid(p):
        k, t0 = p
        return model.g_inv(k * np.clip(t - t0, 0, None)) - a

    try:
        sol = least_squares(resid, [k0, t00], x_scale=[abs(k0) + 1e-12, 1.0],
                            bounds=([0, -np.inf], [np.inf, t.min()]))
        k_a, t0 = sol.x
        rss = float(np.sum(sol.fun ** 2))
    except Exception:  # pragma: no cover - fall back to linear values
        k_a, t0 = k0, t00
        rss = float(np.sum(resid([k0, t00]) ** 2))
    return ModelFit(model, lf.slope, lf.slope_se, lf.r2, durbin_watson(lf.residuals),
                    float(k_a), float(t0), rss, aic(rss, len(a), 2), len(a), lf)


def rank_models(conv: Conversion, models: Sequence = DEFAULT_MODELS,
                alpha_window=(0.05, 0.95), t_ref: Optional[float] = None) -> ModelRanking:
    """Fit all ``models`` and rank them (AIC in alpha space; R2 also given)."""
    fits = [fit_model(conv, m, alpha_window, t_ref) for m in models]
    return ModelRanking(fits, tuple(alpha_window))


# ---------------------------------------------------------------------------
# Arrhenius
# ---------------------------------------------------------------------------
@dataclass
class ArrheniusResult:
    Ea: float              # J/mol
    Ea_se: float
    Ea_ci: Tuple[float, float]
    A: float               # same unit as k
    lnA_se: float
    A_ci: Tuple[float, float]
    r2: float
    n: int
    T_C: np.ndarray
    k: np.ndarray
    fit: LinFit = field(repr=False, default=None)

    @property
    def Ea_kJ(self) -> float:
        return self.Ea / 1000.0

    def k_at(self, T_C):
        return self.A * np.exp(-self.Ea / (R_GAS * (np.asarray(T_C) + 273.15)))

    def summary(self, unit: str = "1/min") -> str:
        lo, hi = (v / 1000 for v in self.Ea_ci)
        return (f"Ea = {self.Ea_kJ:.1f} kJ/mol (95% CI {lo:.1f} to {hi:.1f}), "
                f"k0 = {self.A:.3g} {unit}, R2 = {self.r2:.3f}, n = {self.n}")


def arrhenius(T_C, k) -> ArrheniusResult:
    """Fit ln k = ln k0 - Ea/(R T) to rate constants at temperatures ``T_C``."""
    T_C = np.asarray(T_C, dtype=float)
    k = np.asarray(k, dtype=float)
    ok = k > 0
    if ok.sum() < 2:
        raise ValueError("need at least two positive rate constants")
    T_C, k = T_C[ok], k[ok]
    x = 1.0 / (T_C + 273.15)
    lf = linfit(x, np.log(k))
    Ea = -lf.slope * R_GAS
    lo, hi = lf.ci("slope")
    ilo, ihi = lf.ci("intercept")
    return ArrheniusResult(Ea, lf.slope_se * R_GAS, (-hi * R_GAS, -lo * R_GAS),
                           float(np.exp(lf.intercept)), lf.intercept_se,
                           (float(np.exp(ilo)), float(np.exp(ihi))), lf.r2, lf.n, T_C, k, lf)


# ---------------------------------------------------------------------------
# JMAK / Hancock-Sharp
# ---------------------------------------------------------------------------
#: Hancock & Sharp (1972) ranges of the Avrami exponent m, as quoted in
#: Güleç (2024): diffusion 0.54-0.62, first order / phase boundary 1.00-1.24,
#: Avrami-Erofeev 2.00-3.00.
HANCOCK_SHARP_BANDS = (
    ("diffusion-controlled", 0.54, 0.62),
    ("first-order / phase-boundary", 1.00, 1.24),
    ("nucleation and growth (Avrami-Erofeev)", 2.00, 3.00),
)


@dataclass
class JMAKResult:
    m: float
    m_se: float
    B: float
    r2: float
    n: int
    mechanism: str
    in_band: bool
    fit: LinFit = field(repr=False, default=None)


def classify_avrami_exponent(m: float) -> Tuple[str, bool]:
    """Map a JMAK exponent onto the nearest Hancock-Sharp mechanism band.

    Returns ``(mechanism, in_band)``; values between bands are assigned to
    the nearer band edge and flagged ``in_band=False``.
    """
    best, dist = None, np.inf
    for name, lo, hi in HANCOCK_SHARP_BANDS:
        if lo <= m <= hi:
            return name, True
        d = lo - m if m < lo else m - hi
        if d < dist:
            best, dist = name, d
    return best, False


def jmak(conv: Conversion, alpha_window=(0.15, 0.5), t_ref: Optional[float] = None) -> JMAKResult:
    """ln[-ln(1-alpha)] = ln B + m ln t  (Güleç 2024, Eq. 13).

    The default window 0.15-0.5 is the one used by Hancock & Sharp (1972) to
    derive the mechanism bands. ``t_ref`` is the time origin (stage start).
    """
    t_ref = conv.time[0] if t_ref is None else t_ref
    mask = conv.window(*alpha_window) & (conv.time > t_ref)
    if mask.sum() < 4:
        raise ValueError("too few points for JMAK analysis in the alpha window")
    t = conv.time[mask] - t_ref
    y = np.log(-np.log(1 - conv.alpha[mask]))
    lf = linfit(np.log(t), y)
    mech, inb = classify_avrami_exponent(lf.slope)
    return JMAKResult(lf.slope, lf.slope_se, float(np.exp(lf.intercept)), lf.r2, lf.n, mech,
                      inb, lf)


def local_avrami_exponent(conv: Conversion, t_ref: Optional[float] = None,
                          alpha_window=(0.02, 0.98)) -> pd.DataFrame:
    """Local exponent m(alpha) = d ln[-ln(1-alpha)] / d ln t.

    A drift of m along alpha shows a change of controlling mechanism within a
    single run (e.g. from nucleation to diffusion control).
    """
    t_ref = conv.time[0] if t_ref is None else t_ref
    mask = conv.window(*alpha_window) & (conv.time > t_ref)
    t = conv.time[mask] - t_ref
    a = conv.alpha[mask]
    x, y = np.log(t), np.log(-np.log(1 - a))
    m = np.gradient(y, x)
    return pd.DataFrame({"alpha": a, "m_local": m})
