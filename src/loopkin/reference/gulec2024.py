"""Published kinetic results of the anchor paper, used for validation.

Güleç, F. (2024). Kinetic analysis of solid fuel combustion in chemical
looping for clean energy conversion. Fuel, 378, 132911.
https://doi.org/10.1016/j.fuel.2024.132911  (CC BY 4.0)

Values are transcribed from Tables 2-5.  ``phi`` is the oxygen excess ratio
(CuO : coal relative to stoichiometric).  Raw TGA data are "available on
request" from the author; these tables are what can be checked without them.
"""

import pandas as pd

CITATION = ("Güleç, F. (2024). Kinetic analysis of solid fuel combustion in chemical "
            "looping for clean energy conversion. Fuel, 378, 132911. "
            "https://doi.org/10.1016/j.fuel.2024.132911")

TEMPERATURES_C = (750, 800, 850, 900, 950)
HEATING_RATE_K_MIN = 500.0
CUO_PER_G_COAL_STOICH = 22.74     # g CuO per g coal at phi = 1.0 (CuO -> Cu2O + 1/2 O2)
COAL_PROXIMATE_WT = {"moisture": 0.5, "volatile_matter": 16.1, "fixed_carbon": 70.0,
                     "ash": 13.4}

# --- Table 4: isothermal stage (Stage 3), contracting-sphere model R3 ------------
# k in 1/min at 750-950 °C; Arrhenius Ea (kJ/mol), k0 (1/min), R2.
TABLE4_K = {
    0.5: (2.6e-3, 1.1e-2, 6.2e-2, 1.1e-1, 1.8e-1),
    # The printed 900 °C value for phi = 1.0 is "3.3 x 10^-3", which breaks the
    # monotonic trend (k at 850 °C is 1.1e-1) and is inconsistent with the
    # tabulated Ea/k0; 3.3e-1 is almost certainly intended (see validation).
    1.0: (7.6e-3, 3.3e-2, 1.1e-1, 3.3e-1, 6.6e-1),
    2.0: (3.5e-3, 2.1e-2, 5.8e-2, 2.7e-1, 5.0e-1),
}
TABLE4_K_AS_PRINTED_PHI1 = (7.6e-3, 3.3e-2, 1.1e-1, 3.3e-3, 6.6e-1)
TABLE4_R2 = {
    0.5: (0.945, 0.949, 0.928, 0.894, 0.761),
    1.0: (0.986, 0.985, 0.996, 0.954, 0.949),
    2.0: (0.988, 0.992, 0.991, 0.988, 0.945),
}
TABLE4_ARRHENIUS = {   # phi: (Ea kJ/mol, k0 1/min, R2)
    0.5: (225.97, 1.14e9, 0.958),
    1.0: (234.28, 7.84e9, 0.994),
    2.0: (261.20, 8.9e10, 0.988),
}

# --- Table 3: non-isothermal stages, Coats-Redfern with first-order model ------
# Stage 1 (~450-580 °C, averaged over runs); Stage 2 from end of stage 1 to T_iso.
TABLE3_STAGE1 = {      # phi: (Ea kJ/mol, k0 1/s, R2)
    0.5: (182.15, 1.8e11, 0.944),
    1.0: (119.82, 1.0e8, 0.958),
    2.0: (106.14, 7.1e4, 0.982),
}
TABLE3_STAGE2 = {      # phi: {T_iso: (Ea kJ/mol, k0 1/s, R2)}
    0.5: {750: (20.78, 2.8e-2, 0.965), 800: (20.84, 3.0e-2, 0.881),
          850: (31.17, 1.6e-1, 0.911), 900: (31.77, 1.9e-1, 0.808),
          950: (43.29, 9.4e-1, 0.882)},
    1.0: {750: (39.24, 6.8e-1, 0.986), 800: (32.25, 2.0e-1, 0.923),
          850: (36.52, 4.6e-1, 0.808), 900: (49.40, 4.0e0, 0.903),
          950: (53.08, 5.0e0, 0.866)},
    2.0: {750: (43.38, 7.4e-1, 0.995), 800: (44.66, 8.7e-1, 0.957),
          850: (52.48, 3.0e0, 0.889), 900: (62.84, 1.2e1, 0.851),
          950: (73.08, 4.9e1, 0.892)},
}

# --- Table 5: JMAK constants for the isothermal stage ------------------------------
TABLE5_M = {
    0.5: (0.39, 0.45, 0.58, 1.15, 1.63),
    1.0: (0.65, 0.95, 1.07, 1.38, 2.13),
    2.0: (0.72, 0.85, 0.93, 1.55, 2.63),
}
TABLE5_B = {
    0.5: (1.7e-3, 3.5e-3, 1.3e-2, 6.2e-3, 3.0e-2),
    1.0: (2.4e-3, 3.6e-3, 8.3e-3, 2.0e-2, 1.4e-2),
    2.0: (1.2e-3, 2.7e-3, 6.0e-3, 1.0e-2, 1.1e-2),
}

# Mechanism conclusions stated in Section 3.3.4 of the paper.
PAPER_MECHANISM_CONCLUSIONS = [
    ("750 °C, phi = 0.5", "diffusion-controlled (oxygen diffusion from CuO), m = 0.39"),
    ("850-900 °C, phi = 1.0", "shift to first-order / phase-boundary control"),
    ("phi = 2.0", "additional carrier removes diffusion limitation: first-order control"),
    ("950 °C", "Avrami-Erofeev nucleation and growth, m = 1.63-2.63"),
]

# --- Table 2: stage temperature ranges, conversion and max rates (non-isothermal)
TABLE2_STAGE2_ALPHA_END = {   # fractional conversion at the end of Stage 2
    0.5: {750: 0.14, 800: 0.18, 850: 0.28, 900: 0.40, 950: 0.40},
    1.0: {750: 0.19, 800: 0.22, 850: 0.40, 900: 0.58, 950: 0.71},
    2.0: {750: 0.12, 800: 0.18, 850: 0.32, 900: 0.56, 950: 0.74},
}
TABLE2_STAGE1_ALPHA_END = {0.5: 0.04, 1.0: 0.06, 2.0: 0.03}


def table4_frame() -> pd.DataFrame:
    rows = []
    for phi, ks in TABLE4_K.items():
        for T, k, r2 in zip(TEMPERATURES_C, ks, TABLE4_R2[phi]):
            rows.append({"phi": phi, "T_C": T, "k_per_min": k, "R2": r2})
    return pd.DataFrame(rows)


def table5_frame() -> pd.DataFrame:
    rows = []
    for phi, ms in TABLE5_M.items():
        for T, m, B in zip(TEMPERATURES_C, ms, TABLE5_B[phi]):
            rows.append({"phi": phi, "T_C": T, "m": m, "B": B})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Data recovered from the vector figures of the paper
# (validation/extract_gulec2024_figures.py -> validation/data/gulec2024/)
# ---------------------------------------------------------------------------
from pathlib import Path as _Path

FIGURE_DATA_DIR = _Path(__file__).resolve().parents[3] / "validation" / "data" / "gulec2024"

#: Inconsistencies found while checking the published tables/figures.
FINDINGS = [
    "Table 4: k(900 °C, phi = 1.0) is printed as 3.3e-3; 3.3e-1 reproduces the paper's own "
    "Ea, k0 and R2 and the Fig. 5 data.",
    "Fig. 1c: the 950 °C weight curve (phi = 1.0) is a copy of the phi = 0.5 curve of Fig. 1a "
    "(identical values point by point) and is inconsistent with the phi = 1.0 conversion in "
    "Fig. 2b.",
    "Table 4: the 750 °C rate constants are not those of the 1-20 min points plotted in Fig. 5 "
    "(k is 1.3-1.7x larger there); they are reproduced by fitting to ~50 min (phi = 0.5, 1.0) "
    "or ~150 min (phi = 2.0).",
    "Fig. 4b/d/f: the equation labelled 750 °C is the fit of the 800 °C series (it matches "
    "Table 3's 800 °C entry).",
]


def _figure_csv(sub, name, data_dir=None):
    import pandas as pd
    p = _Path(data_dir or FIGURE_DATA_DIR) / sub / name
    if not p.exists():
        raise FileNotFoundError(f"{p} not found - run validation/extract_gulec2024_figures.py")
    return pd.read_csv(p)


def figure_alpha(phi, T, data_dir=None):
    """Paper's fractional conversion alpha(t) from Fig. 2 (time_min, alpha)."""
    return _figure_csv("fig2_alpha", f"phi{phi}_{T}C.csv", data_dir)


def figure_r3_points(phi, T, data_dir=None):
    """Points fitted with the R3 model in Fig. 5 (time_min, g_R3)."""
    return _figure_csv("fig5_r3", f"phi{phi}_{T}C.csv", data_dir)


def figure_coats_redfern_points(phi, stage, T, data_dir=None):
    """Points of the Coats-Redfern plots of Fig. 4 (inv_RT [mol/J], y)."""
    return _figure_csv("fig4_coats_redfern", f"phi{phi}_S{stage}_{T}C.csv", data_dir)


def figure_fit_window(phi, T, data_dir=None):
    """Time window (min) of the R3 fit shown in Fig. 5."""
    d = figure_r3_points(phi, T, data_dir)
    return float(d.time_min.min()), float(d.time_min.max())


def figure_run(phi, T, data_dir=None):
    """A complete run (time, sample temperature, weight %) from Fig. 1 as a
    :class:`loopkin.TGARun`, with ``metadata['mf_mg']`` set to the final mass
    Mf implied by the paper's own alpha (Fig. 2): alpha = (100 - w)/(100 - Mf).

    For phi = 1.0 at 950 °C the published weight curve is a duplicate of the
    phi = 0.5 one (see FINDINGS), so the weight is rebuilt from the paper's
    alpha with the median Mf of the other phi = 1.0 runs.
    """
    import numpy as np
    from ..io import TGARun

    w = _figure_csv("fig1_runs", f"phi{phi}_{T}C.csv", data_dir)
    if (phi, T) == (1.0, 950):
        mf = float(np.median([_implied_mf(1.0, t, data_dir) for t in (750, 800, 850, 900)]))
        a = figure_alpha(phi, T, data_dir)
        t = a.time_min.to_numpy()
        weight = 100 - a.alpha.to_numpy() * (100 - mf)
        temp = np.interp(t, w.time_min, w.temperature_C)
        note = "weight rebuilt from Fig. 2b alpha (Fig. 1c curve is a duplicate)"
    else:
        mf = _implied_mf(phi, T, data_dir)
        t, temp, weight = (w.time_min.to_numpy(), w.temperature_C.to_numpy(),
                           w.weight_pct.to_numpy())
        note = "Fig. 1 weight and temperature"
    return TGARun(t, temp, weight, "%", None,
                  {"mf_mg": mf, "phi": phi, "T_iso_C": T, "source": note,
                   "citation": CITATION}, f"phi{phi}_{T}C")


def _implied_mf(phi, T, data_dir=None):
    import numpy as np
    w = _figure_csv("fig1_runs", f"phi{phi}_{T}C.csv", data_dir)
    a = figure_alpha(phi, T, data_dir)
    aw = np.interp(w.time_min, a.time_min, a.alpha, right=np.nan)
    m = (aw > 0.1) & np.isfinite(aw)
    return float(100 - np.median((100 - w.weight_pct[m]) / aw[m]))


def figure_runs(phi, data_dir=None):
    """The five runs (750-950 °C) of one oxygen-excess ratio."""
    return [figure_run(phi, T, data_dir) for T in TEMPERATURES_C]
