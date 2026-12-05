"""Non-isothermal kinetics: Coats-Redfern model fitting and isoconversional
methods (Friedman, KAS, OFW), plus isothermal isoconversional analysis.

Isoconversional methods follow the ICTAC Kinetics Committee recommendations
(Vyazovkin et al. 2011, Thermochim. Acta 520, 1-19).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .conversion import Conversion
from .models import DEFAULT_MODELS, KineticModel, get_model
from .stats import R_GAS, LinFit, durbin_watson, linfit, thin

DEFAULT_ALPHAS = np.round(np.arange(0.1, 0.91, 0.05), 3)


def heating_rate(conv: Conversion, mask=None) -> float:
    """Mean heating rate (K/min) over the points in ``mask``."""
    t, T = (conv.time, conv.temperature) if mask is None else (conv.time[mask],
                                                               conv.temperature[mask])
    return float(linfit(t, T).slope)


# ---------------------------------------------------------------------------
# Coats-Redfern
# ---------------------------------------------------------------------------
@dataclass
class CoatsRedfernResult:
    model: KineticModel
    Ea: float                 # J/mol
    Ea_se: float
    Ea_ci: Tuple[float, float]
    A_per_s: float
    A_per_min: float
    r2: float
    dw: float
    beta: float               # K/min used
    n: int
    T_range: Tuple[float, float]
    fit: LinFit = field(repr=False, default=None)

    @property
    def Ea_kJ(self):
        return self.Ea / 1000.0

    def as_dict(self):
        return {"model": self.model.code, "Ea_kJ_mol": self.Ea_kJ,
                "Ea_ci_low": self.Ea_ci[0] / 1000, "Ea_ci_high": self.Ea_ci[1] / 1000,
                "A_per_s": self.A_per_s, "A_per_min": self.A_per_min, "R2": self.r2,
                "durbin_watson": self.dw, "beta_K_min": self.beta, "n": self.n,
                "T_start_C": self.T_range[0], "T_end_C": self.T_range[1]}


def coats_redfern(conv: Conversion, model="F1", beta: Optional[float] = None,
                  alpha_window=(0.05, 0.95)) -> CoatsRedfernResult:
    """Coats-Redfern fit:  ln[g(alpha)/T^2] = ln[A R / (beta Ea)] - Ea/(R T).

    This is the method of Güleç (2024), Eq. (8), generalised to any model.
    ``beta`` is the heating rate in K/min; if omitted it is measured from the
    temperature trace inside the fitting window.  A is returned in both 1/s
    and 1/min (the paper reports 1/s).
    """
    model = get_model(model) if isinstance(model, str) else model
    mask = conv.window(*alpha_window)
    if mask.sum() < 5:
        raise ValueError(f"fewer than 5 points in alpha window {alpha_window}")
    if beta is None:
        beta = heating_rate(conv, mask)
    if beta <= 0:
        raise ValueError("Coats-Redfern needs a positive heating rate")
    idx = np.flatnonzero(mask)
    idx = idx[thin(len(idx))]
    T = conv.temperature_K[idx]
    y = np.log(model.g(conv.alpha[idx]) / T ** 2)
    lf = linfit(1.0 / T, y)
    Ea = -lf.slope * R_GAS
    lo, hi = lf.ci("slope")
    A_min = beta * Ea * np.exp(lf.intercept) / R_GAS if Ea > 0 else np.nan
    return CoatsRedfernResult(model, Ea, lf.slope_se * R_GAS, (-hi * R_GAS, -lo * R_GAS),
                              A_min / 60.0, A_min, lf.r2, durbin_watson(lf.residuals), beta,
                              lf.n, (float(T.min() - 273.15), float(T.max() - 273.15)), lf)


def coats_redfern_models(conv: Conversion, models: Sequence = DEFAULT_MODELS,
                         beta: Optional[float] = None, alpha_window=(0.05, 0.95)) -> pd.DataFrame:
    """Coats-Redfern for several models, sorted by R2 (best first).

    Note: with a single heating rate, model-fitting cannot separate Ea from
    the model (kinetic compensation) - use isoconversional results to judge.
    """
    rows = [coats_redfern(conv, m, beta, alpha_window).as_dict() for m in models]
    return pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# isoconversional
# ---------------------------------------------------------------------------
def _at_alpha(conv: Conversion, alphas, what: str):
    """Interpolate T (K), time (min) or rate (1/min) at given alpha values,
    using the monotone envelope of alpha."""
    a = np.maximum.accumulate(conv.alpha)
    keep = np.concatenate([[True], np.diff(a) > 0])
    a = a[keep]
    src = {"T": conv.temperature_K, "t": conv.time, "rate": conv.rate}[what][keep]
    out = np.interp(alphas, a, src, left=np.nan, right=np.nan)
    return out


def _iso_table(alphas, xs, ys, factor, label):
    rows = []
    for j, a in enumerate(alphas):
        x, y = xs[:, j], ys[:, j]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 2:
            rows.append({"alpha": a, "Ea_kJ_mol": np.nan, "Ea_se": np.nan, "ci_low": np.nan,
                         "ci_high": np.nan, "R2": np.nan, "n": int(ok.sum()),
                         "intercept": np.nan})
            continue
        lf = linfit(x[ok], y[ok])
        lo, hi = lf.ci("slope")
        Ea = factor * lf.slope * R_GAS / 1000
        ci = sorted([factor * lo * R_GAS / 1000, factor * hi * R_GAS / 1000])
        rows.append({"alpha": a, "Ea_kJ_mol": Ea, "Ea_se": abs(factor) * lf.slope_se * R_GAS / 1000,
                     "ci_low": ci[0], "ci_high": ci[1], "R2": lf.r2, "n": lf.n,
                     "intercept": lf.intercept})
    df = pd.DataFrame(rows)
    df.attrs["method"] = label
    return df


def friedman(convs: Sequence[Conversion], alphas=DEFAULT_ALPHAS) -> pd.DataFrame:
    """Friedman: ln(d alpha/dt)_alpha,i = ln[A f(alpha)] - E_alpha/(R T_alpha,i).

    Works for any temperature programme (including isothermal series).
    """
    alphas = np.asarray(alphas, dtype=float)
    X = np.array([1 / _at_alpha(c, alphas, "T") for c in convs])
    r = np.array([_at_alpha(c, alphas, "rate") for c in convs])
    with np.errstate(invalid="ignore", divide="ignore"):
        Y = np.where(r > 0, np.log(r), np.nan)
    return _iso_table(alphas, X, Y, -1.0, "Friedman")


def kas(convs: Sequence[Conversion], betas: Optional[Sequence[float]] = None,
        alphas=DEFAULT_ALPHAS) -> pd.DataFrame:
    """Kissinger-Akahira-Sunose: ln(beta_i/T_alpha,i^2) = const - E_alpha/(R T_alpha,i)."""
    alphas = np.asarray(alphas, dtype=float)
    betas = _betas(convs, betas)
    T = np.array([_at_alpha(c, alphas, "T") for c in convs])
    Y = np.log(np.asarray(betas)[:, None] / T ** 2)
    return _iso_table(alphas, 1 / T, Y, -1.0, "KAS")


def ofw(convs: Sequence[Conversion], betas: Optional[Sequence[float]] = None,
        alphas=DEFAULT_ALPHAS) -> pd.DataFrame:
    """Ozawa-Flynn-Wall: ln(beta_i) = const - 1.052 E_alpha/(R T_alpha,i)."""
    alphas = np.asarray(alphas, dtype=float)
    betas = _betas(convs, betas)
    T = np.array([_at_alpha(c, alphas, "T") for c in convs])
    Y = np.repeat(np.log(np.asarray(betas))[:, None], len(alphas), axis=1)
    return _iso_table(alphas, 1 / T, Y, -1.0 / 1.052, "OFW")


def _betas(convs, betas):
    if betas is None:
        betas = []
        for c in convs:
            betas.append(heating_rate(c, c.window(0.05, 0.95)))
    if len(betas) != len(convs):
        raise ValueError("one heating rate per run is required")
    if len(set(np.round(betas, 6))) < 2:
        raise ValueError("isoconversional methods need at least two different heating rates")
    return betas


def isothermal_isoconversional(convs: Sequence[Conversion], alphas=DEFAULT_ALPHAS,
                               t_refs: Optional[Sequence[float]] = None) -> pd.DataFrame:
    """Integral isoconversional method for isothermal runs:
    ln t_alpha,i = const + E_alpha/(R T_i).

    ``t_refs`` are the time origins (isothermal onset) of each run.
    """
    alphas = np.asarray(alphas, dtype=float)
    if t_refs is None:
        t_refs = [c.time[0] for c in convs]
    X, Y = [], []
    for c, t0 in zip(convs, t_refs):
        t = _at_alpha(c, alphas, "t") - t0
        with np.errstate(invalid="ignore", divide="ignore"):
            Y.append(np.where(t > 0, np.log(t), np.nan))
        X.append(np.full(len(alphas), 1 / float(np.median(c.temperature_K))))
    return _iso_table(alphas, np.array(X), np.array(Y), 1.0, "isothermal integral")


def ea_variation(df: pd.DataFrame) -> float:
    """Relative spread (max - min)/mean of E_alpha over the alpha range."""
    e = df["Ea_kJ_mol"].dropna().to_numpy()
    if len(e) < 2 or np.mean(e) == 0:
        return np.nan
    return float((e.max() - e.min()) / abs(np.mean(e)))
