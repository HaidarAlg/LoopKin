"""Recover the data behind the figures of Güleç (2024), Fuel 378, 132911.

The figures in the published PDF are vector graphics exported from
spreadsheet charts, so every plotted point is stored exactly in the PDF -
including points outside the visible axis range (hidden by the plot's clip
path).  This script reads the vector paths with PyMuPDF, calibrates each
axis from its tick marks and writes the series to CSV:

* ``fig1_runs/phi{phi}_{T}C.csv``   time_min, temperature_C, weight_pct
  (Fig. 1a/c/e: full runs incl. the isothermal hold beyond the 2.5 min axis)
* ``fig2_alpha/phi{phi}_{T}C.csv``  time_min, alpha        (Fig. 2a-c)
* ``fig4_coats_redfern/phi{phi}_S{1,2}_{T}C.csv`` inv_RT, y  (Fig. 4, fitted points)
* ``fig5_r3/phi{phi}_{T}C.csv``     time_min, g_R3         (Fig. 5a-c, fitted points)

The article is open access under CC BY 4.0; the derived data are
redistributed with attribution (see data/gulec2024/README.md).

    pip install pymupdf
    python validation/extract_gulec2024_figures.py path/to/paper.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf

OUT = Path(__file__).parent / "data" / "gulec2024"
TEMPS = (950, 900, 850, 800, 750)  # legend order in every figure

# series colours (Fig. 1, 2, 5: standard palette; Fig. 4: theme palette)
STD = {(0.753, 0.0, 0.0): 950, (0.0, 0.69, 0.314): 900, (0.439, 0.188, 0.627): 850,
       (0.0, 0.439, 0.753): 800, (0.0, 0.69, 0.941): 750}
THEME = {(0.753, 0.314, 0.302): 950, (0.608, 0.733, 0.349): 900, (0.502, 0.392, 0.635): 850,
         (0.31, 0.506, 0.741): 800, (0.294, 0.675, 0.776): 750}


def _rgb(c):
    return tuple(round(v, 3) for v in c) if c else None


# ---------------------------------------------------------------------------
# axis calibration from tick marks
# ---------------------------------------------------------------------------
def _tick_paths(page):
    """Black, thin paths made only of parallel short line segments."""
    out = []
    for d in page.get_drawings():
        if _rgb(d.get("color")) != (0.0, 0.0, 0.0) or not d.get("width") or d["width"] > 0.7:
            continue
        its = d["items"]
        if len(its) < 4 or any(it[0] != "l" for it in its):
            continue
        segs = [(it[1], it[2]) for it in its]
        if all(abs(a.y - b.y) < 0.01 for a, b in segs):
            out.append(("y", segs[0][0].x, sorted({round(a.y, 2) for a, _ in segs})))
        elif all(abs(a.x - b.x) < 0.01 for a, b in segs):
            out.append(("x", segs[0][0].y, sorted({round(a.x, 2) for a, _ in segs})))
    return out


class Axis:
    """Linear pixel -> value map from evenly spaced ticks."""

    def __init__(self, ticks, kind, at, lo, hi, start=None, bottom=None, tol=1.5):
        cands = [t for t in ticks if t[0] == kind and abs(t[1] - at) < tol
                 and (start is None or abs(t[2][0] - start) < 3)
                 and (bottom is None or abs(t[2][-1] - bottom) < 3)]
        if len(cands) != 1:
            raise RuntimeError(f"{kind}-axis at {at}: found {len(cands)} candidates")
        pos = np.array(cands[0][2])
        steps = np.diff(pos)
        if np.ptp(steps) > 0.03 * steps.mean():
            raise RuntimeError(f"ticks of {kind}-axis at {at} are not evenly spaced")
        self.p0, self.p1 = pos[0], pos[-1]
        # x: left = low; y: top (small coordinate) = high
        self.v0, self.v1 = (lo, hi) if kind == "x" else (hi, lo)
        self.n_ticks = len(pos)

    def __call__(self, p):
        return self.v0 + (np.asarray(p) - self.p0) / (self.p1 - self.p0) * (self.v1 - self.v0)


# ---------------------------------------------------------------------------
# series extraction
# ---------------------------------------------------------------------------
def polylines(page, x_start, y_range, colours, dashed=None):
    """Stroked polylines starting at the panel's left edge, keyed by T."""
    out = {}
    for d in page.get_drawings():
        col = _rgb(d.get("color"))
        if col not in colours or d.get("fill") is not None:
            continue
        if any(it[0] not in ("l", "c") for it in d["items"]):
            continue
        is_dashed = d.get("dashes", "[] 0") not in ("[] 0", None)
        if dashed is not None and is_dashed != dashed:
            continue
        pts = [d["items"][0][1]] + [it[-1] for it in d["items"]]
        if abs(pts[0].x - x_start) > 1.0 or not (y_range[0] - 5 <= pts[0].y <= y_range[1] + 5):
            continue
        if len(pts) < 50:            # legend sample line
            continue
        T = colours[col]
        if T in out:
            raise RuntimeError(f"two series for {T} °C in panel at {x_start}")
        out[T] = np.array([(p.x, p.y) for p in pts])
    return out


def markers(page, rect, colours, isolation=6.0):
    """Centres of filled circular markers inside ``rect`` keyed by T.
    Isolated markers (legend symbols) are dropped."""
    pts = {}
    for d in page.get_drawings():
        col = _rgb(d.get("fill"))
        if col not in colours or len(d["items"]) != 4 or d["rect"].width > 5:
            continue
        c = (d["rect"].x0 + d["rect"].x1) / 2, (d["rect"].y0 + d["rect"].y1) / 2
        if rect.contains(pymupdf.Point(*c)):
            pts.setdefault(colours[col], set()).add((round(c[0], 3), round(c[1], 3)))
    out = {}
    for T, s in pts.items():
        a = np.array(sorted(s))
        if len(a) > 2:
            dist = np.sqrt(((a[:, None, :] - a[None, :, :]) ** 2).sum(-1))
            np.fill_diagonal(dist, np.inf)
            a = a[dist.min(1) < isolation]
        out[T] = a
    return out


# ---------------------------------------------------------------------------
def main(pdf_path):
    doc = pymupdf.open(pdf_path)
    summary = []

    # ---- Fig. 1a/c/e: weight (solid, left axis) and temperature (dashed, right axis)
    page = doc[4]
    ticks = _tick_paths(page)
    for phi, (xa, ya, ra) in {0.5: (163.2, 156.8, 274.6), 1.0: (296.8, 156.6, 275.4),
                              2.0: (431.9, 156.2, 275.1)}.items():
        X = Axis(ticks, "x", xa, 0, 2.5, start=ya + 2.3)
        W = Axis(ticks, "y", ya, 84, 100, bottom=xa)
        Tm = Axis(ticks, "y", ra, 0, 1000, bottom=xa)
        yr = (min(W.p0, W.p1), max(W.p0, W.p1))
        solid = polylines(page, X.p0, yr, STD, dashed=False)
        dash = polylines(page, X.p0, yr, STD, dashed=True)
        for T in TEMPS:
            s, d = solid[T], dash[T]
            # the two series share the spreadsheet time column but may differ by a
            # leading empty cell -> put temperature on the weight time base
            if np.any(np.diff(s[:, 0]) <= 0) or np.any(np.diff(d[:, 0]) <= 0):
                raise RuntimeError("non-monotonic time in a series")
            if abs(len(s) - len(d)) > 2 or abs(s[-1, 0] - d[-1, 0]) > 0.5:
                raise RuntimeError("weight and temperature series do not share a time base")
            df = pd.DataFrame({"time_min": X(s[:, 0]),
                               "temperature_C": Tm(np.interp(s[:, 0], d[:, 0], d[:, 1])),
                               "weight_pct": W(s[:, 1])})
            _save(df, "fig1_runs", f"phi{phi}_{T}C.csv")
            summary.append(("Fig1", phi, T, len(df), df.time_min.max()))

    # ---- Fig. 2a-c: alpha vs time
    page = doc[5]
    ticks = _tick_paths(page)
    for phi, (xa, ya, top) in {0.5: (173.3, 148.3, 0.55), 1.0: (172.0, 335.0, 1.0),
                               2.0: (347.6, 145.4, 1.0)}.items():
        X = Axis(ticks, "x", xa, 0, 20, start=ya + 1.9)
        A = Axis(ticks, "y", ya, 0, top, bottom=xa)
        yr = (min(A.p0, A.p1), max(A.p0, A.p1))
        for T, s in polylines(page, X.p0, yr, STD).items():
            df = pd.DataFrame({"time_min": X(s[:, 0]), "alpha": A(s[:, 1])})
            _save(df, "fig2_alpha", f"phi{phi}_{T}C.csv")
            summary.append(("Fig2", phi, T, len(df), df.time_min.max()))

    # ---- Fig. 4: Coats-Redfern points (x = 1/RT in mol/J, y = ln[-ln(1-x)/T^2])
    page = doc[7]
    ticks = _tick_paths(page)
    panels = {  # (phi, stage): (x-axis y, y-axis x, x-range, y-range)
        (0.5, 1): (184.6, 131.4, (0.00014, 0.00017), (-22, -15)),
        (0.5, 2): (185.3, 328.8, (0.00009, 0.00015), (-17, -14.5)),
        (1.0, 1): (352.2, 131.3, (0.00014, 0.00017), (-20, -15)),
        (1.0, 2): (352.6, 328.9, (0.00009, 0.00015), (-17, -13.5)),
        (2.0, 1): (515.6, 131.1, (0.00014, 0.00017), (-20, -16)),
        (2.0, 2): (514.7, 329.0, (0.00009, 0.00015), (-17, -13.5)),
    }
    for (phi, st), (xa, ya, xr, yr_) in panels.items():
        X = Axis(ticks, "x", xa, *xr, start=ya + 2.6)
        Y = Axis(ticks, "y", ya, *yr_, bottom=xa)
        rect = pymupdf.Rect(X.p0 - 1, min(Y.p0, Y.p1) - 1, X.p1 + 1, max(Y.p0, Y.p1) + 1)
        for T, a in markers(page, rect, THEME).items():
            df = pd.DataFrame({"inv_RT": X(a[:, 0]), "y": Y(a[:, 1])}).sort_values("inv_RT")
            _save(df, "fig4_coats_redfern", f"phi{phi}_S{st}_{T}C.csv")
            summary.append((f"Fig4 S{st}", phi, T, len(df), np.nan))

    # ---- Fig. 5a-c: R3 points, g = 1-(1-X)^(1/3) vs t
    page = doc[8]
    ticks = _tick_paths(page)
    for phi, (xa, ya, top) in {0.5: (333.9, 154.2, 0.25), 1.0: (333.9, 325.9, 0.7),
                               2.0: (483.0, 152.1, 0.8)}.items():
        X = Axis(ticks, "x", xa, 0, 20, start=ya + 2.1)
        Y = Axis(ticks, "y", ya, 0, top, bottom=xa)
        rect = pymupdf.Rect(X.p0 - 1, min(Y.p0, Y.p1) - 1, X.p1 + 1, max(Y.p0, Y.p1) + 1)
        for T, a in markers(page, rect, STD).items():
            df = pd.DataFrame({"time_min": X(a[:, 0]), "g_R3": Y(a[:, 1])}).sort_values("time_min")
            _save(df, "fig5_r3", f"phi{phi}_{T}C.csv")
            summary.append(("Fig5", phi, T, len(df), df.time_min.max()))

    s = pd.DataFrame(summary, columns=["figure", "phi", "T_C", "points", "t_max_min"])
    print(s.to_string(index=False))


def _save(df, sub, name):
    p = OUT / sub
    p.mkdir(parents=True, exist_ok=True)
    df.to_csv(p / name, index=False, float_format="%.6g")


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[1] / "1-s2.0-S001623612402060X-main (1).pdf"
    main(sys.argv[1] if len(sys.argv) > 1 else default)
