"""Loading TGA exports into a common :class:`TGARun` container.

Internal units: time in minutes, temperature in degrees Celsius, mass in the
unit of the export (mg or %).  Column names and units are detected from the
header (TA Instruments TRIOS, NETZSCH Proteus, Mettler STARe and plain CSV
exports all work as long as the header names the quantities), and can always
be given explicitly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

KELVIN = 273.15


@dataclass
class TGARun:
    """One TGA measurement.

    Parameters
    ----------
    time : minutes.
    temperature : degrees Celsius (sample temperature).
    mass : mg or % (see ``mass_unit``).
    gas : optional per-point gas label/flag (e.g. "N2"/"air"), used to split
        redox cycles.
    metadata : free-form dictionary (sample mass, heating rate, gas flow,
        oxygen-excess ratio, ...).  Diagnostics read ``sample_mass_mg`` and
        ``gas_flow_ml_min`` from here when present.
    """

    time: np.ndarray
    temperature: np.ndarray
    mass: np.ndarray
    mass_unit: str = "mg"
    gas: Optional[np.ndarray] = None
    metadata: Dict = field(default_factory=dict)
    name: str = "run"

    def __post_init__(self):
        self.time = np.asarray(self.time, dtype=float)
        self.temperature = np.asarray(self.temperature, dtype=float)
        self.mass = np.asarray(self.mass, dtype=float)
        n = len(self.time)
        if not (len(self.temperature) == len(self.mass) == n):
            raise ValueError("time, temperature and mass must have the same length")
        if n < 3:
            raise ValueError("a TGA run needs at least 3 points")
        if self.gas is not None:
            self.gas = np.asarray(self.gas)
            if len(self.gas) != n:
                raise ValueError("gas must have the same length as time")
        order = np.argsort(self.time, kind="stable")
        # drop repeated / near-duplicate time stamps (they make derivatives blow up)
        t_sorted = self.time[order]
        span = float(t_sorted[-1] - t_sorted[0]) or 1.0
        keep = np.concatenate([[True], np.diff(t_sorted) > 1e-9 * span])
        order = order[keep]
        if len(order) != n or np.any(order != np.arange(n)):
            self.time, self.temperature, self.mass = (
                self.time[order], self.temperature[order], self.mass[order])
            if self.gas is not None:
                self.gas = self.gas[order]

    # ------------------------------------------------------------------ props
    @property
    def temperature_K(self) -> np.ndarray:
        return self.temperature + KELVIN

    @property
    def time_s(self) -> np.ndarray:
        return self.time * 60.0

    def __len__(self) -> int:
        return len(self.time)

    def slice(self, start: int, stop: int, name: Optional[str] = None) -> "TGARun":
        """Return the points ``start:stop`` as a new run (metadata copied)."""
        return TGARun(
            self.time[start:stop].copy(), self.temperature[start:stop].copy(),
            self.mass[start:stop].copy(), self.mass_unit,
            None if self.gas is None else self.gas[start:stop].copy(),
            dict(self.metadata), name or f"{self.name}[{start}:{stop}]",
        )

    def to_frame(self) -> pd.DataFrame:
        df = pd.DataFrame({"time_min": self.time, "temperature_C": self.temperature,
                           f"mass_{self.mass_unit}": self.mass})
        if self.gas is not None:
            df["gas"] = self.gas
        return df

    def to_csv(self, path) -> None:
        self.to_frame().to_csv(path, index=False)


# ---------------------------------------------------------------------------
# column detection
# ---------------------------------------------------------------------------
_TIME_KEYS = ("time", "zeit", "t/", "t (")
_TEMP_KEYS = ("temp", "sample temperature", "ts", "tr")
_MASS_KEYS = ("weight", "mass", "tg", "masse", "gewicht")
_GAS_KEYS = ("gas", "purge", "atmosphere", "segment gas")


def _norm(name: str) -> str:
    return name.strip().lstrip("#").strip().lower()


def _find(cols: Sequence[str], keys, exclude=()) -> Optional[str]:
    for key in keys:
        for c in cols:
            n = _norm(c)
            if any(x in n for x in exclude):
                continue
            if n.startswith(key) or (len(key) > 3 and key in n):
                return c
    return None


def _time_factor(col: str) -> float:
    n = _norm(col)
    if re.search(r"\b(s|sec|seconds?)\b|\(s\)|/s\b", n):
        return 1 / 60
    if re.search(r"\b(h|hr|hours?)\b|\(h\)|/h\b", n):
        return 60.0
    return 1.0  # minutes by default (TRIOS, Proteus)


def _temp_is_kelvin(col: str) -> bool:
    n = _norm(col)
    return bool(re.search(r"\(k\)|/k\b|\bkelvin\b|\[k\]", n))


def _mass_unit(col: str) -> str:
    n = _norm(col)
    if "%" in n or "percent" in n:
        return "%"
    if re.search(r"\bug\b|µg|\(ug\)|/ug", n):
        return "ug"
    if re.search(r"\(g\)|/g\b|\[g\]", n):
        return "g"
    return "mg"


def _split(line: str, delim: str):
    return line.split() if delim == "ws" else line.split(delim)


def _isnum(tok: str, delim: str = ",") -> bool:
    tok = tok.strip()
    if delim == ";":
        tok = tok.replace(",", ".")  # European decimal comma
    try:
        float(tok)
        return True
    except ValueError:
        return False


def _read_table(path: Path) -> pd.DataFrame:
    raw = None
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            text = path.read_text(encoding=enc)
        except UnicodeError:
            continue
        if "\x00" not in text:
            raw = text
            break
    if raw is None:  # pragma: no cover
        raise IOError(f"cannot decode {path}")
    lines = raw.splitlines()

    # choose the delimiter giving the most numeric fields in the last lines
    probe = [ln for ln in lines if ln.strip()][-20:]

    def score(d):
        return float(np.median([sum(_isnum(t, d) for t in _split(ln, d) if t.strip())
                                for ln in probe])) if probe else 0.0

    delim = max([",", ";", "\t", "ws"], key=score)

    first_data = None
    for i, ln in enumerate(lines):
        toks = [t for t in _split(ln, delim) if t.strip()]
        if len(toks) >= 3 and sum(_isnum(t, delim) for t in toks) >= max(3, len(toks) - 1):
            first_data = i
            break
    if first_data is None:
        raise ValueError(f"no numeric data block found in {path}")
    header_idx = first_data - 1
    while header_idx >= 0 and not lines[header_idx].strip():
        header_idx -= 1
    header = ([h.strip() for h in _split(lines[header_idx], delim) if h.strip()]
              if header_idx >= 0 else None)

    rows = []
    for ln in lines[first_data:]:
        toks = [t.strip() for t in _split(ln, delim)]
        if delim == "ws":
            toks = [t for t in toks if t]
        if not any(toks):
            continue
        rows.append([t.replace(",", ".") if delim == ";" else t for t in toks])
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    df = pd.DataFrame(rows)
    df = df.apply(lambda s: pd.to_numeric(s, errors="coerce"))
    df = df.dropna(axis=1, how="all")
    # restore textual columns (e.g. gas labels) that are entirely non-numeric
    for j in range(width):
        if j not in df.columns:
            col = pd.Series([r[j] for r in rows])
            if col.str.len().gt(0).any():
                df[j] = col
    df = df[sorted(df.columns)]
    if header and len(header) == width:
        df.columns = [header[j] for j in df.columns]
    else:
        df.columns = [f"col{j}" for j in df.columns]
    return df


def read_tga(path, *, time_col: Optional[str] = None, temp_col: Optional[str] = None,
             mass_col: Optional[str] = None, gas_col: Optional[str] = None,
             time_unit: Optional[str] = None, temp_unit: Optional[str] = None,
             mass_unit: Optional[str] = None, name: Optional[str] = None,
             metadata: Optional[Dict] = None) -> TGARun:
    """Read a TGA export (CSV / TXT) into a :class:`TGARun`.

    Columns are auto-detected from the header; pass ``time_col`` etc. to
    override.  Units are parsed from the column names (``Time (s)``,
    ``Temp./K``, ``Weight (%)`` ...) unless given via ``time_unit``
    (``"s"``, ``"min"``, ``"h"``), ``temp_unit`` (``"C"``, ``"K"``) and
    ``mass_unit`` (``"mg"``, ``"g"``, ``"ug"``, ``"%"``).
    """
    path = Path(path)
    df = _read_table(path)
    cols = list(df.columns)
    tcol = time_col or _find(cols, _TIME_KEYS)
    Tcol = temp_col or _find(cols, _TEMP_KEYS, exclude=("time", "rate", "deriv"))
    mcol = mass_col or _find(cols, _MASS_KEYS, exclude=("deriv", "dtg", "rate", "/min"))
    if None in (tcol, Tcol, mcol):
        if df.shape[1] >= 3 and all(c.startswith("col") for c in cols):
            tcol, Tcol, mcol = cols[:3]
        else:
            raise ValueError(
                f"could not identify time/temperature/mass columns in {path.name}: {cols}. "
                "Pass time_col=, temp_col=, mass_col= explicitly.")
    gcol = gas_col or _find(cols, _GAS_KEYS)

    t = pd.to_numeric(df[tcol], errors="coerce").to_numpy()
    T = pd.to_numeric(df[Tcol], errors="coerce").to_numpy()
    m = pd.to_numeric(df[mcol], errors="coerce").to_numpy()
    ok = np.isfinite(t) & np.isfinite(T) & np.isfinite(m)
    t, T, m = t[ok], T[ok], m[ok]

    tf = {"s": 1 / 60, "min": 1.0, "h": 60.0}[time_unit] if time_unit else _time_factor(tcol)
    t = t * tf
    if (temp_unit or ("K" if _temp_is_kelvin(Tcol) else "C")).upper() == "K":
        T = T - KELVIN
    mu = mass_unit or _mass_unit(mcol)
    if mu == "g":
        m, mu = m * 1000.0, "mg"
    elif mu == "ug":
        m, mu = m / 1000.0, "mg"
    gas = df[gcol].to_numpy()[ok] if gcol is not None else None
    meta = {"source_file": str(path), "columns": {"time": tcol, "temperature": Tcol,
                                                  "mass": mcol, "gas": gcol}}
    meta.update(metadata or {})
    return TGARun(t, T, m, mu, gas, meta, name or path.stem)


def read_many(paths, **kwargs):
    """Read several files with the same options; returns a list of runs."""
    return [read_tga(p, **kwargs) for p in paths]
