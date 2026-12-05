"""Solid-state kinetic model library.

Each model provides the differential form f(alpha), the integral form
g(alpha) = integral_0^alpha d(alpha)/f(alpha) and its inverse, so that

    d(alpha)/dt = k(T) f(alpha)        and        g(alpha) = integral k(T) dt.

Definitions follow Khawam & Flanagan (2006), J. Phys. Chem. B 110, 17315.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

import numpy as np
from scipy.optimize import brentq

_EPS = 1e-12


def _clip(alpha):
    return np.clip(np.asarray(alpha, dtype=float), _EPS, 1.0 - _EPS)


@dataclass(frozen=True)
class KineticModel:
    """A solid-state reaction model.

    Attributes
    ----------
    code : short ICTAC-style code (e.g. ``"F1"``, ``"R3"``, ``"D4"``).
    name : human-readable mechanism name.
    family : one of ``"order"``, ``"geometrical"``, ``"diffusion"``,
        ``"nucleation"`` - used when translating JMAK exponents into mechanisms.
    """

    code: str
    name: str
    family: str
    _f: Callable[[np.ndarray], np.ndarray]
    _g: Callable[[np.ndarray], np.ndarray]
    _g_inv: Callable[[np.ndarray], np.ndarray]

    def f(self, alpha):
        """Differential form f(alpha)."""
        return self._f(_clip(alpha))

    def g(self, alpha):
        """Integral form g(alpha)."""
        return self._g(_clip(alpha))

    def g_inv(self, g):
        """Inverse of the integral form: alpha such that g(alpha) = g."""
        g = np.maximum(np.asarray(g, dtype=float), 0.0)
        return np.clip(self._g_inv(g), 0.0, 1.0)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"KineticModel({self.code}: {self.name})"


def _numeric_inverse(g_func, g_max):
    """Vectorised inverse of a monotone g on (0, 1) by bracketing."""

    def inv(gv):
        gv = np.atleast_1d(np.asarray(gv, dtype=float))
        out = np.empty_like(gv)
        for i, val in enumerate(gv.ravel()):
            if val <= 0:
                out.flat[i] = 0.0
            elif val >= g_max:
                out.flat[i] = 1.0
            else:
                out.flat[i] = brentq(lambda a: g_func(a) - val, 0.0, 1.0 - 1e-15,
                                     xtol=1e-14)
        return out

    return inv


def _avrami(n: float) -> KineticModel:
    return KineticModel(
        code=f"A{n:g}",
        name=f"Avrami-Erofeev nucleation and growth (n = {n:g})",
        family="nucleation",
        _f=lambda a: n * (1 - a) * (-np.log(1 - a)) ** ((n - 1) / n),
        _g=lambda a: (-np.log(1 - a)) ** (1 / n),
        _g_inv=lambda g: 1 - np.exp(-(g ** n)),
    )


def _contracting(n: int, shape: str) -> KineticModel:
    return KineticModel(
        code=f"R{n}",
        name=f"Contracting {shape} (phase-boundary controlled)",
        family="geometrical",
        _f=lambda a: n * (1 - a) ** ((n - 1) / n),
        _g=lambda a: 1 - (1 - a) ** (1 / n),
        _g_inv=lambda g: 1 - (1 - np.minimum(g, 1.0)) ** n,
    )


def _d2_g(a):
    return (1 - a) * np.log(1 - a) + a


def _d4_g(a):
    return 1 - 2 * a / 3 - (1 - a) ** (2 / 3)


MODELS: Dict[str, KineticModel] = {}


def _register(m: KineticModel) -> None:
    MODELS[m.code] = m


_register(KineticModel(
    "F1", "First order (random nucleation)", "order",
    _f=lambda a: 1 - a,
    _g=lambda a: -np.log(1 - a),
    _g_inv=lambda g: 1 - np.exp(-g),
))
_register(KineticModel(
    "F2", "Second order", "order",
    _f=lambda a: (1 - a) ** 2,
    _g=lambda a: 1 / (1 - a) - 1,
    _g_inv=lambda g: 1 - 1 / (1 + g),
))
_register(_contracting(2, "cylinder"))
_register(_contracting(3, "sphere (shrinking core)"))
_register(KineticModel(
    "D1", "One-dimensional diffusion", "diffusion",
    _f=lambda a: 1 / (2 * a),
    _g=lambda a: a ** 2,
    _g_inv=lambda g: np.sqrt(g),
))
_register(KineticModel(
    "D2", "Two-dimensional diffusion (Valensi)", "diffusion",
    _f=lambda a: -1 / np.log(1 - a),
    _g=_d2_g,
    _g_inv=_numeric_inverse(lambda a: _d2_g(a), 1.0),
))
_register(KineticModel(
    "D3", "Three-dimensional diffusion (Jander)", "diffusion",
    _f=lambda a: 3 * (1 - a) ** (2 / 3) / (2 * (1 - (1 - a) ** (1 / 3))),
    _g=lambda a: (1 - (1 - a) ** (1 / 3)) ** 2,
    _g_inv=lambda g: 1 - (1 - np.sqrt(np.minimum(g, 1.0))) ** 3,
))
_register(KineticModel(
    "D4", "Three-dimensional diffusion (Ginstling-Brounshtein)", "diffusion",
    _f=lambda a: 3 / (2 * ((1 - a) ** (-1 / 3) - 1)),
    _g=_d4_g,
    _g_inv=_numeric_inverse(lambda a: _d4_g(a), 1 / 3),
))
_register(_avrami(1.5))
_register(_avrami(2))
_register(_avrami(3))
_register(KineticModel(
    "P2", "Power law (n = 1/2)", "nucleation",
    _f=lambda a: 2 * a ** 0.5,
    _g=lambda a: a ** 0.5,
    _g_inv=lambda g: np.minimum(g, 1.0) ** 2,
))

#: Models listed in the project brief, in the order they are reported.
DEFAULT_MODELS = ("F1", "R2", "R3", "D1", "D2", "D3", "D4", "A2", "A3", "P2")


def get_model(code: str) -> KineticModel:
    """Look up a model by code, e.g. ``get_model("R3")``."""
    try:
        return MODELS[code.upper()]
    except KeyError:
        raise KeyError(f"Unknown kinetic model {code!r}; available: {sorted(MODELS)}") from None


def avrami_model(n: float) -> KineticModel:
    """Avrami-Erofeev model with an arbitrary exponent n."""
    return _avrami(n)
