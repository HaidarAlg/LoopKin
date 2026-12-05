"""Linear regression with uncertainty, and residual diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats as _st

R_GAS = 8.314462618  # J/(mol K)


@dataclass
class LinFit:
    slope: float
    intercept: float
    slope_se: float
    intercept_se: float
    r2: float
    n: int
    residuals: np.ndarray
    cov: float = 0.0  # covariance(slope, intercept)
    x: np.ndarray = None
    y: np.ndarray = None

    def ci(self, which: str = "slope", level: float = 0.95) -> tuple:
        """Two-sided confidence interval for slope or intercept."""
        val, se = ((self.slope, self.slope_se) if which == "slope"
                   else (self.intercept, self.intercept_se))
        if self.n <= 2 or not np.isfinite(se):
            return (np.nan, np.nan)
        t = _st.t.ppf(0.5 + level / 2, self.n - 2)
        return (val - t * se, val + t * se)

    def predict(self, x):
        return self.slope * np.asarray(x) + self.intercept


def linfit(x, y, through_origin: bool = False) -> LinFit:
    """Ordinary least squares y = a x + b with standard errors."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 2:
        raise ValueError("need at least two finite points for a linear fit")
    if through_origin:
        a = float(np.dot(x, y) / np.dot(x, x))
        b = 0.0
        res = y - a * x
        dof = max(n - 1, 1)
        s2 = float(np.dot(res, res) / dof)
        a_se = float(np.sqrt(s2 / np.dot(x, x)))
        b_se = 0.0
        cov = 0.0
        ss_tot = float(np.dot(y, y))  # uncentred R2 for origin fits
    else:
        xm = x.mean()
        sxx = float(np.sum((x - xm) ** 2))
        if sxx == 0:
            raise ValueError("x has zero variance")
        a = float(np.sum((x - xm) * (y - y.mean())) / sxx)
        b = float(y.mean() - a * xm)
        res = y - (a * x + b)
        dof = max(n - 2, 1)
        s2 = float(np.dot(res, res) / dof)
        a_se = float(np.sqrt(s2 / sxx)) if n > 2 else np.nan
        b_se = float(np.sqrt(s2 * (1 / n + xm ** 2 / sxx))) if n > 2 else np.nan
        cov = float(-xm * s2 / sxx) if n > 2 else np.nan
        ss_tot = float(np.sum((y - y.mean()) ** 2))
    ss_res = float(np.dot(res, res))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return LinFit(a, b, a_se, b_se, r2, n, res, cov, x, y)


def durbin_watson(residuals) -> float:
    """Durbin-Watson statistic: ~2 for independent residuals, <1 means
    strongly autocorrelated residuals, i.e. a systematically wrong model."""
    r = np.asarray(residuals, dtype=float)
    if len(r) < 3 or np.dot(r, r) == 0:
        return np.nan
    return float(np.sum(np.diff(r) ** 2) / np.dot(r, r))


def aic(rss: float, n: int, k: int) -> float:
    """Akaike information criterion for least squares (small-sample corrected)."""
    rss = max(rss, 1e-300)
    a = n * np.log(rss / n) + 2 * k
    if n - k - 1 > 0:
        a += 2 * k * (k + 1) / (n - k - 1)
    return float(a)


def thin(n: int, max_points: int = 400) -> np.ndarray:
    """Evenly spaced indices so fits are not dominated by dense sampling."""
    if n <= max_points:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_points).round().astype(int))
