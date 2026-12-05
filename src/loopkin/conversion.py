"""Converting mass signals into extent of reaction (alpha).

The definitions follow Güleç (2024), Fuel 378, 132911, Eqs. (1)-(3):

* fractional reduction  x_R = (M0 - Mt) / (M0 - Mf)
* fractional oxidation  x_O = (Mt - Mf) / (Mox - Mf)
* combustion efficiency = (w_c0 - w_cf) / w_c0 * 100

plus oxygen-carrier forms based on the carrier's oxygen transport capacity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .clean import derivative
from .io import TGARun

#: Oxygen transport capacity (mass fraction of O released) for common
#: carrier reactions, R_OC = (m_ox - m_red) / m_ox.
OXYGEN_CAPACITY = {
    "CuO/Cu2O": 15.999 / (2 * 79.545) ,   # 2CuO -> Cu2O + 1/2 O2 (CLOU)
    "CuO/Cu": 15.999 / 79.545,
    "Fe2O3/Fe3O4": 15.999 / (3 * 159.69),
    "Mn2O3/Mn3O4": 15.999 / (3 * 157.87),
    "Co3O4/CoO": 15.999 / 240.80,
    "NiO/Ni": 15.999 / 74.69,
}


@dataclass
class Conversion:
    """Extent of reaction on the run's time base."""

    time: np.ndarray          # min
    temperature: np.ndarray   # °C
    alpha: np.ndarray
    rate: np.ndarray          # d(alpha)/dt, 1/min
    definition: str

    @property
    def temperature_K(self):
        return self.temperature + 273.15

    def window(self, lo: float, hi: float):
        """Boolean mask of points with lo <= alpha <= hi."""
        return (self.alpha >= lo) & (self.alpha <= hi)

    def subset(self, mask) -> "Conversion":
        return Conversion(self.time[mask], self.temperature[mask], self.alpha[mask],
                          self.rate[mask], self.definition)


def _finish(run: TGARun, alpha: np.ndarray, definition: str, clip: bool,
            smooth_window: Optional[int]) -> Conversion:
    if clip:
        alpha = np.clip(alpha, 0.0, 1.0)
    rate = derivative(run.time, alpha, smooth_window)
    return Conversion(run.time.copy(), run.temperature.copy(), alpha, rate, definition)


def fractional_reduction(run: TGARun, m0: Optional[float] = None, mf: Optional[float] = None,
                         clip: bool = True, smooth_window: Optional[int] = None) -> Conversion:
    """x_R = (M0 - Mt)/(M0 - Mf)  (Güleç 2024, Eq. 2).

    ``m0`` defaults to the first mass, ``mf`` to the minimum mass. For the
    paper's definition ``mf`` is the mass of the completely combusted mixture
    (reduced carrier + ash) - pass it explicitly when known.
    """
    m0 = run.mass[0] if m0 is None else m0
    mf = run.mass.min() if mf is None else mf
    if m0 == mf:
        raise ValueError("m0 equals mf: no mass change to convert")
    return _finish(run, (m0 - run.mass) / (m0 - mf), "reduction: (M0-Mt)/(M0-Mf)", clip,
                   smooth_window)


def fractional_oxidation(run: TGARun, mf: Optional[float] = None, mox: Optional[float] = None,
                         clip: bool = True, smooth_window: Optional[int] = None) -> Conversion:
    """x_O = (Mt - Mf)/(Mox - Mf)  (Güleç 2024, Eq. 3)."""
    mf = run.mass[0] if mf is None else mf
    mox = run.mass.max() if mox is None else mox
    if mox == mf:
        raise ValueError("mox equals mf: no mass change to convert")
    return _finish(run, (run.mass - mf) / (mox - mf), "oxidation: (Mt-Mf)/(Mox-Mf)", clip,
                   smooth_window)


def carrier_conversion(run: TGARun, m_ox: float, capacity: float, mode: str = "reduction",
                       clip: bool = True, smooth_window: Optional[int] = None) -> Conversion:
    """Oxygen-carrier conversion relative to its oxygen transport capacity.

    ``capacity`` is R_OC (mass fraction, e.g. ``OXYGEN_CAPACITY["CuO/Cu2O"]``)
    or a measured value; ``m_ox`` is the fully oxidised carrier mass.
    Reduction: alpha = (m_ox - m)/(R_OC m_ox); oxidation: alpha = 1 - that.
    """
    x = (m_ox - run.mass) / (capacity * m_ox)
    if mode == "oxidation":
        x = 1.0 - x
    elif mode != "reduction":
        raise ValueError("mode must be 'reduction' or 'oxidation'")
    return _finish(run, x, f"carrier {mode}, R_OC={capacity:.4f}", clip, smooth_window)


def mass_loss_conversion(run: TGARun, clip: bool = True,
                         smooth_window: Optional[int] = None) -> Conversion:
    """Generic alpha from first to last mass (decomposition / single step)."""
    m0, mf = run.mass[0], run.mass[-1]
    if m0 == mf:
        raise ValueError("no net mass change")
    return _finish(run, (m0 - run.mass) / (m0 - mf), "mass change: (m0-m)/(m0-mf)", clip,
                   smooth_window)


def combustion_efficiency(w_c0: float, w_cf: float) -> float:
    """Combustion wt.% = (w_c0 - w_cf)/w_c0 * 100  (Güleç 2024, Eq. 1).

    ``w_c0``: combustible part of the coal (volatiles + fixed carbon);
    ``w_cf``: un-combusted part remaining at the end of the step.
    """
    return (w_c0 - w_cf) / w_c0 * 100.0


def renormalise(conv: Conversion, mask, mode: str = "stage") -> Conversion:
    """Re-express alpha within a stage.

    ``"global"``: keep alpha as is.
    ``"stage"``: (alpha - alpha_start)/(alpha_end - alpha_start), i.e. the stage
        is treated as its own reaction running to completion.
    ``"remaining"``: (alpha - alpha_start)/(1 - alpha_start); appropriate for a
        final stage that may not reach completion within the hold time.
    """
    sub = conv.subset(mask)
    if mode == "global":
        return sub
    a0 = sub.alpha[0]
    if mode == "stage":
        span = sub.alpha[-1] - a0
    elif mode == "remaining":
        span = 1.0 - a0
    else:
        raise ValueError("mode must be 'global', 'stage' or 'remaining'")
    if span <= 0:
        raise ValueError("stage shows no conversion")
    a = np.clip((sub.alpha - a0) / span, 0.0, 1.0)
    return Conversion(sub.time, sub.temperature, a, sub.rate / span,
                      f"{conv.definition} | {mode}-normalised")
