"""Build (and execute) validation/gulec2024_from_figures.ipynb.

    python validation/build_figures_notebook.py [--no-exec]
"""

import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md(r"""
# Validation on the paper's own curves: Güleç (2024)

The raw TGA files are not public. However, the figures of the article are **vector
graphics exported from spreadsheet charts**, so every plotted point is stored exactly in the
PDF, including points beyond the visible axes. `validation/extract_gulec2024_figures.py`
reads them back with the axes calibrated from the tick marks. That gives:

| Data | Source | Use here |
|---|---|---|
| 15 complete runs: time, sample temperature, weight % (2 400–18 000 points each, up to 150 min) | Fig. 1a/c/e | input to the full LoopKin pipeline |
| the paper's α(t) for the same runs | Fig. 2a–c | Mf, i.e. the paper's α definition |
| the points the paper fitted with Coats-Redfern | Fig. 4 | checks Table 3 |
| the points the paper fitted with R3 | Fig. 5a–c | checks Table 4 and the fit windows |

This is the "digitised published curves" route from the project brief. Because the chart
data are exact, there is no hand-digitising error: differences come from the method, not
from the clicking.

The article is CC BY 4.0; the derived data are in `validation/data/gulec2024/`, with
attribution.
""")
code(r"""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import loopkin as lk
from loopkin import diagnostics as dg
from loopkin.reference import gulec2024 as G
pd.set_option("display.precision", 4); pd.set_option("display.width", 150)
PHIS, TS = (0.5, 1.0, 2.0), G.TEMPERATURES_C
COL = {950: "#c00000", 900: "#00b050", 850: "#7030a0", 800: "#0070c0", 750: "#00b0f0"}
""")

md("## 1. The recovered runs\n\nFig. 1a is re-plotted from the recovered data, with the full hold shown on a log time axis.")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for T in TS:
    r = pd.read_csv(G.FIGURE_DATA_DIR / "fig1_runs" / f"phi0.5_{T}C.csv")
    axes[0].plot(r.time_min, r.weight_pct, color=COL[T], lw=1, label=f"{T} °C")
    axes[0].plot(r.time_min, 84 + r.temperature_C / 1000 * 16, "--", color=COL[T], lw=0.8)
    axes[1].semilogx(r.time_min, r.weight_pct, color=COL[T], lw=1)
axes[0].set_xlim(0, 2.5); axes[0].set_ylim(84, 100.5); axes[0].legend(fontsize=7)
axes[0].set_title("as published (0-2.5 min; dashed = T, right scale 0-1000 °C)", fontsize=9)
axes[1].set_title("same series, complete hold (hidden in the PDF)", fontsize=9)
for a in axes: a.set_xlabel("time / min"); a.set_ylabel("weight / %")
plt.tight_layout()
summary = pd.DataFrame([{"phi": p, "T_C": T, "points": len(r), "t_end_min": r.time[-1],
                         "T_max_C": r.temperature.max(), "Mf_pct": r.metadata["mf_mg"]}
                        for p in PHIS for T in TS for r in [G.figure_run(p, T)]])
summary.pivot(index="phi", columns="T_C", values="t_end_min")
""")
md(r"""
`Mf_pct` is the final mass implied by the paper's own conversion: α = (100 − w)/(100 − Mf),
from Fig. 2 against Fig. 1. It is constant within each run to about 1 wt % or better (5–95 %
range), which confirms that the paper's α is the **global** fractional reduction of Eq. 2. The
furnace overshoots the set point by up to ~17 °C at 750 °C (`T_max_C`). LoopKin's isothermal
onset detection has been made robust to this.
""")
code("summary.pivot(index='phi', columns='T_C', values='Mf_pct').round(1)")

md(r"""
### Finding: the φ = 1.0 / 950 °C weight curve in Fig. 1c is a duplicate

Its values are identical, point by point, to the φ = 0.5 / 950 °C curve of Fig. 1a. Every
other pair of runs differs by at least 0.9 wt %. It also disagrees with the φ = 1.0
conversion plotted in Fig. 2b, so the figure shows the wrong series. The loader rebuilds
that run from Fig. 2b.
""")
code(r"""
W = {(p, T): pd.read_csv(G.FIGURE_DATA_DIR / "fig1_runs" / f"phi{p}_{T}C.csv").weight_pct.to_numpy() for p in PHIS for T in TS}
import itertools
d = sorted((np.abs(W[a][5:2400] - W[b][5:2400]).max(), a, b) for a, b in itertools.combinations(W, 2))
pd.DataFrame([{"run A": a, "run B": b, "max |Δw| / wt%": v} for v, a, b in d[:4]])
""")

# ------------------------------------------------------------------- Table 4
md(r"""
## 2. Isothermal stage (Table 4): the points the paper fitted

Refitting the Fig. 5 points with LoopKin's linear g(α) = kt + c fit (R3):
""")
code(r"""
rows = []
for p in PHIS:
    for i, T in enumerate(TS):
        d = G.figure_r3_points(p, T); lf = lk.stats.linfit(d.time_min, d.g_R3)
        rows.append({"phi": p, "T_C": T, "window_min": f"{d.time_min.min():.2f}-{d.time_min.max():.2f}",
                     "k LoopKin": lf.slope, "k Table 4": G.TABLE4_K[p][i], "ratio": lf.slope / G.TABLE4_K[p][i],
                     "R2 LoopKin": lf.r2, "R2 Table 4": G.TABLE4_R2[p][i]})
t4 = pd.DataFrame(rows); t4
""")
md(r"""
**Result.** At 800–950 °C all 12 rate constants are reproduced: k within 0–6 %, R² within
0.003. This confirms the paper's method, which LoopKin now emulates exactly:

- the **global** α;
- R3 with an intercept;
- the time windows shown in Fig. 5.

**Finding: the 750 °C values come from a longer window.** At 750 °C the plotted 1–20 min
points give k 1.3–1.7 × larger than Table 4. Extending the fit window reproduces both k
*and* R² of the table together:
""")
code(r"""
rows = []
for p in PHIS:
    r = G.figure_run(p, 750); c = lk.fractional_reduction(r, mf=r.metadata["mf_mg"])
    g = lk.get_model("R3").g(c.alpha)
    for t1 in (20, 30, 40, 50, 60, 90, 150):
        m = (c.time >= 1.0) & (c.time <= t1); lf = lk.stats.linfit(c.time[m], g[m])
        rows.append({"phi": p, "fit to (min)": t1, "k": lf.slope, "R2": lf.r2})
w = pd.DataFrame(rows)
display(w.pivot(index="fit to (min)", columns="phi", values="k").round(4))
print("Table 4 at 750 °C: k =", {p: G.TABLE4_K[p][0] for p in PHIS}, " R2 =", {p: G.TABLE4_R2[p][0] for p in PHIS})
""")
md(r"""
Table 4's 750 °C entries correspond to fitting up to about 50 min (φ = 0.5 and 1.0) and
about 150 min (φ = 2.0), which matches the methods' "held for 20–60 min (until combustion
completed…)". The bigger point is that at 750 °C **k changes by a factor of 2 depending on
the window**. That happens only when R3 does not describe the data, which agrees with the
paper's own conclusion of diffusion control at 750 °C. LoopKin's linearity check flags it
(Section 5).
""")

# ------------------------------------------------------------------- Table 3
md(r"""
## 3. Non-isothermal stages (Table 3): the Coats-Redfern points

Fig. 4 plots ln[−ln(1−x)/T²] against 1/RT, with x being the **global** conversion (the
values from −16 to −21 in Stage 1 imply x ≤ 0.06). The slope is −Ea.
""")
code(r"""
rows = []
for p in PHIS:
    for T in TS:
        for st in (1, 2):
            d = G.figure_coats_redfern_points(p, st, T); lf = lk.stats.linfit(d.inv_RT, d.y)
            lin = dg.linearity(d.inv_RT, d.y)
            row = {"phi": p, "T_C": T, "stage": st, "Ea LoopKin": -lf.slope / 1000, "R2 LoopKin": lf.r2,
                   "T range °C": f"{1/(8.314462618*d.inv_RT.max())-273.15:.0f}-{1/(8.314462618*d.inv_RT.min())-273.15:.0f}",
                   "Ea drift between halves": lin.value}
            if st == 2:
                row.update({"Ea Table 3": G.TABLE3_STAGE2[p][T][0], "R2 Table 3": G.TABLE3_STAGE2[p][T][2]})
            rows.append(row)
t3 = pd.DataFrame(rows)
t3[t3.stage == 2][["phi", "T_C", "T range °C", "Ea LoopKin", "Ea Table 3", "R2 LoopKin", "R2 Table 3"]]
""")
md("**Stage 2: all 15 activation energies and R² values of Table 3 are reproduced exactly** (to 0.1 kJ/mol).")
code(r"""
s1 = t3[t3.stage == 1].groupby("phi")["Ea LoopKin"].agg(["mean", "min", "max"])
s1["Table 3 (average)"] = [G.TABLE3_STAGE1[p][0] for p in s1.index]; s1
""")
md(r"""
Stage 1 is reported in Table 3 as an average over 750–950 °C. That average is reproduced
for φ = 2.0 (106.1 vs 106.14 kJ/mol) but not for φ = 0.5 (168 vs 182) or φ = 1.0 (104 vs
120). The per-run values spread over 84–207 kJ/mol, so the "average" depends on which runs
and points were used. The equations printed in Fig. 4b/d/f under "750 °C" are those of the
800 °C series, so the legend is mislabelled.

**Are the Coats-Redfern plots straight?** LoopKin's linearity check compares the slope of
the first and second halves of each plot:
""")
code(r"""
t3["flag"] = np.where(t3["Ea drift between halves"] > 0.15, "curved", "ok")
display(t3.pivot_table(index=["phi", "stage"], columns="T_C", values="Ea drift between halves").round(2))
print((t3.flag == "curved").sum(), "of", len(t3), "Coats-Redfern plots are curved (apparent Ea drifts > 15 %)")
""")
md(r"""
28 of the 30 plots are curved: the apparent Ea changes by 16–200 % across each stage. The
reported R² values of 0.81–0.99 do not reveal this. A single first-order Ea per
non-isothermal stage is therefore only a rough summary, which is exactly the
"fitting always returns an answer" risk the brief warns about.
""")

# ------------------------------------------------------------------- pipeline
md(r"""
## 4. The full LoopKin pipeline on the recovered runs

### 4a. Emulating the paper's choices

The settings are global α, R3, the Fig. 5 time windows, and a JMAK time origin at t = 0 of
the file. The input is the recovered weight and temperature traces, *not* the Fig. 5
points, so the loader, the α conversion, the stage handling and the fits are all exercised.
""")
code(r"""
EMU = dict(arrhenius_model="R3", iso_mode="global", iso_alpha_window=(0, 1),
           jmak_t_origin="run", jmak_window=(0.001, 0.999))
res_emu, rows = {}, []
for p in PHIS:
    win = {T: G.figure_fit_window(p, T) for T in TS}
    r = lk.analyze_clc_series(G.figure_runs(p), iso_t_window=win, **EMU); res_emu[p] = r
    k = r.isothermal_table().k_per_min.to_numpy(); jm = r.jmak_table()
    for i, T in enumerate(TS):
        rows.append({"phi": p, "T_C": T, "k": k[i], "k/k_Table4": k[i] / G.TABLE4_K[p][i],
                     "m": jm.m.iloc[i], "m Table 5": G.TABLE5_M[p][i],
                     "mechanism": jm.mechanism.iloc[i],
                     "same class as paper": lk.classify_avrami_exponent(jm.m.iloc[i])[0] == lk.classify_avrami_exponent(G.TABLE5_M[p][i])[0]})
emu = pd.DataFrame(rows); emu
""")
code(r"""
rows = []
for p in PHIS:
    k = emu[emu.phi == p].k.to_numpy()
    rows.append({"phi": p,
                 "Ea 800-950 LoopKin": lk.arrhenius(TS[1:], k[1:]).Ea_kJ,
                 "Ea 800-950 from Table-4 k": lk.arrhenius(TS[1:], G.TABLE4_K[p][1:]).Ea_kJ,
                 "Ea 750-950 LoopKin (Fig.5 windows)": lk.arrhenius(TS, k).Ea_kJ,
                 "Ea Table 4": G.TABLE4_ARRHENIUS[p][0]})
pd.DataFrame(rows).round(1)
""")
md(r"""
- **k at 800–950 °C:** within 7 % of Table 4 for all 12 runs, so the 800–950 °C Ea agrees
  within 1.5 %.
- **750–950 °C Ea:** 4–11 % lower than Table 4. This comes *only* from the 750 °C window
  (Section 2). With the inferred longer windows it matches:
""")
code(r"""
rows = []
for p, t750 in ((0.5, 50), (1.0, 50), (2.0, 150)):
    win = {T: G.figure_fit_window(p, T) for T in TS}; win[750] = (win[750][0], t750)
    r = lk.analyze_clc_series(G.figure_runs(p), iso_t_window=win, **EMU)
    rows.append({"phi": p, "750 °C window to (min)": t750, "Ea LoopKin": r.arrhenius.Ea_kJ, "Ea Table 4": G.TABLE4_ARRHENIUS[p][0],
                 "k0 LoopKin": r.arrhenius.A, "k0 Table 4": G.TABLE4_ARRHENIUS[p][1], "R2": r.arrhenius.r2})
pd.DataFrame(rows)
""")
md(r"""
**JMAK (Table 5).** With the paper's time origin, m reproduces Table 5 to ±0.15 in 11 of
15 runs, and the mechanism *class* agrees in 14 of 15 runs. The constant B could not be
reproduced under any convention tested, so the paper's definition of B remains unclear.

The JMAK exponent depends strongly on the **time origin**. Measured from the isothermal
onset instead of the start of the file, the same data give completely different m:
""")
code(r"""
r0 = lk.analyze_clc_series(G.figure_runs(1.0), iso_t_window={T: G.figure_fit_window(1.0, T) for T in TS},
                           **{**EMU, "jmak_t_origin": "onset"})
pd.DataFrame({"T_C": TS, "m (origin = file start, as paper)": res_emu[1.0].jmak_table().m.values,
              "m (origin = isothermal onset)": r0.jmak_table().m.values, "m Table 5": G.TABLE5_M[1.0]}).round(2)
""")
md("Mechanism assignments from m should therefore always state the time origin. LoopKin exposes it as `jmak_t_origin`.")

md(r"""
### 4b. LoopKin's automatic analysis (no manual choices)

What does LoopKin conclude on its own from the same files?
""")
code(r"""
auto = {p: lk.analyze_clc_series(G.figure_runs(p)) for p in PHIS}
rows = []
for p in PHIS:
    st = auto[p].stage_table()
    for T in TS:
        s = st[(st.T_iso_C.round(-1) == T)]
        iso = s[s.kind == "isothermal"].iloc[0]; s1 = s.iloc[0]
        rows.append({"phi": p, "T_C": T, "stage-1 peak °C": s1.T_at_max_rate_C, "stage-1 end °C": s1.T_end_C,
                     "alpha stage-1 end": s1.alpha_end, "Table 2": G.TABLE2_STAGE1_ALPHA_END[p],
                     "alpha at iso onset": iso.alpha_start, "Table 2 (end stage 2)": G.TABLE2_STAGE2_ALPHA_END[p][T]})
pd.DataFrame(rows).round(3)
""")
md(r"""
- **Stage detection on real curves.** The automatic DTG analysis finds the volatiles stage
  peaking at 525–546 °C (paper: maximum about 560 °C, range 450–580 °C).
- **Stage boundaries.** It places the stage 1/2 boundary at the DTG minimum (≈ 590–635 °C);
  the paper uses a fixed 580 °C, which is available as `stage_bounds_C=[580]`.
- **Conversion at the onset.** α at the isothermal onset agrees with Table 2's end-of-stage-2
  conversion within 0.05 in 10 of 15 runs. The larger differences, at 850–950 °C, come from where
  "isothermal" is taken to start: the reaction is fastest exactly at the onset.

What LoopKin says about the isothermal-stage kinetics:
""")
code(r"""
for p in PHIS:
    a = auto[p]; iso = a.isoconversional
    print(f"phi = {p}: consensus model {a.arrhenius_model}; model-free Ea(alpha) {iso.Ea_kJ_mol.min():.0f}-{iso.Ea_kJ_mol.max():.0f} kJ/mol")
    for d in a.diagnostics:
        if d.level in ("warning", "fail"): print("   ", d)
""")
md(r"""
Without being told what to expect, LoopKin reports three things:

- **The automatically fitted Arrhenius plot bends** at high temperature (curvature warning
  for every φ). With the whole hold included, no single model describes the stage at every
  temperature.
- **The model-free Ea(α) varies strongly at φ = 0.5 and 1.0** (fail), so a single Ea is not
  well-founded there. This is consistent with the paper's own JMAK conclusion that the
  mechanism shifts from diffusion to first order to Avrami-Erofeev.
- **At φ = 2.0, Ea(α) is nearly constant** (≈ 270–300 kJ/mol). This is the one oxygen
  excess where a single activation energy is defensible.

These warnings are the point of the tool. The paper's numbers are reproducible, but
LoopKin also shows how much they depend on choices that the R² values do not reveal.
""")

# ------------------------------------------------------------------- Hu 2016
md(r"""
## 5. Independent check of the mass-transfer diagnostic: Hu et al. (2016)

Hu, Donat, Scott & Dennis, *Kinetics of oxygen uncoupling of a copper based oxygen carrier*,
Applied Energy 161 (2016) 92–100 (CC BY 4.0;
[doi:10.1016/j.apenergy.2015.10.006](https://doi.org/10.1016/j.apenergy.2015.10.006)). This
is reference [4] of the brief.

The paper treats the TGA crucible as a Stefan tube, N = (cD/L)·ln[(1−y_b)/(1−y_s)]. LoopKin
now implements the same equations (`stefan_tube_flux`, `bulk_mole_fraction`,
`max_external_rate`) and their resistance-split method, 1/rate = 1/(k_chem(1−X)) + 1/k_mt
(`resistance_split`).

The paper reports:

- the carrier is 60 % CuO, decomposed in Ar;
- the crucible is 4.9 mm × 4 mm with L = 3.5 mm;
- P_eq is 0.0048 bar at 850 °C and 0.047 bar at 950 °C;
- 10.4 mg released ≈0.65 mg of O₂ in 280 s at 900 °C (6.3 % mass loss);
- external transfer is "significant, but not overwhelming", with k_i′/k_g = 5.0–7.4.

The figures are raster images, so only these stated values can be compared.
""")
code(r"""
peq = lambda T: 0.0048 * np.exp(31336 * (1 / 1123.15 - 1 / (T + 273.15)))   # van 't Hoff through the two stated points (ΔH ≈ 260 kJ/mol)
rows = [{"T_C": T, "P_eq / bar": peq(T),
         "max O2 release, 4.9x4 mm crucible / µg s-1": dg.max_external_rate(T, y_bulk=0, y_surface=peq(T), pan_diameter_mm=4.9, diffusion_length_mm=3.5) / 0.06,
         "same, 5.5x2.1 mm crucible / µg s-1": dg.max_external_rate(T, y_bulk=0, y_surface=peq(T), pan_diameter_mm=5.5, diffusion_length_mm=1.6) / 0.06}
        for T in (850, 900, 950)]
display(pd.DataFrame(rows).round(4))
print(dg.external_mass_transfer(0.65 / (280 / 60), 900, y_bulk=0, y_surface=peq(900), pan_diameter_mm=4.9, diffusion_length_mm=3.5))
""")
md(r"""
The mean observed release rate (≈ 2.3 µg/s) is about a third of LoopKin's transport limit
for that crucible, so LoopKin returns a **warning**. That is the same verdict as the paper:
transport is significant but does not fully control the rate. The shallower crucible the
authors chose for the kinetic measurements raises the limit about threefold, which is why
they used it.

The resistance split recovers known chemical and transfer resistances from synthetic data
(tested in `tests/test_looping.py`):
""")
code(r"""
from loopkin.synthetic import transfer_limited_run
rows = []
for kc, km in ((3.0, 0.5), (2.0, 2.0), (1.0, 5.0)):
    s = dg.resistance_split(lk.fractional_reduction(transfer_limited_run(kc, km, noise=2e-4, seed=1), m0=10, mf=9.4))
    rows.append({"k_chem true": kc, "k_chem": s.k_chem, "k_mt true": km, "k_mt": s.k_mt,
                 "transfer share at X=0": s.mt_share_at_start, "verdict": s.diagnostic.level})
pd.DataFrame(rows).round(3)
""")

# ------------------------------------------------------------------- other data
md(r"""
## 6. Other datasets: status

- **ICTAC 2000 Kinetics Project** (Brown et al., Thermochim. Acta 355, 125–143): the
  simulated data (two parallel first-order reactions) and the CaCO₃ data are not available
  online. The ORA record holds metadata only, and the article is paywalled. Next step:
  obtain the article through the university library, or request the data files from the
  ICTAC Kinetics Committee. LoopKin's isoconversional code is meanwhile validated against
  simulations with exactly known parameters (Part F of `reproduce_gulec2024.ipynb`).
- **Data repositories:** a search of Zenodo, Mendeley Data and figshare found no public raw
  TGA dataset for CuO oxygen carriers. The nearest records are a Cu-based CLOU dataset for
  ethane ODH (Zenodo 6631389) and an Fe/Mn ore database (Zenodo 18610021, compiled values,
  not traces).
- **Hu et al. (2016):** used above for the mass-transfer diagnostics. Its raw data are not
  deposited.
""")

md(r"""
## Summary

| Check (data recovered from the paper's figures) | Result |
|---|---|
| Table 4, k at 800–950 °C (12 runs) | reproduced within 0–6 % (R² within 0.003) from the plotted points; within 7 % from the raw curves through the full pipeline |
| Table 4, Ea and k0 (full pipeline on the raw curves) | 225.5 / 235.7 / 261.2 vs 226.0 / 234.3 / 261.2 kJ/mol once the 750 °C fit window is extended to ~50 / ~150 min; with the Fig. 5 windows, 800–950 °C Ea within 1.5 % |
| Table 3, Stage 2 (15 runs) | reproduced exactly (Ea to 0.1 kJ/mol, R²) |
| Table 3, Stage 1 average | φ = 2.0 exact; φ = 0.5 / 1.0 not reproducible from the plotted points |
| Table 5, mechanism class | 14 of 15 runs agree; m depends strongly on the time origin |
| Table 2, stages | volatiles stage found automatically (peak 525–546 °C); α at onset close to Table 2 |
| Diagnostics on real data | 28/30 Coats-Redfern plots curved; Ea(α) not constant at φ = 0.5, 1.0; window-dependent k at 750 °C |
| Mass-transfer check vs Hu et al. (2016) | same verdict ("significant but not overwhelming") |

**Inconsistencies found in the paper** (also in `loopkin.reference.gulec2024.FINDINGS`):
""")
code(r"""
for f in G.FINDINGS: print("•", f)
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = HERE / "gulec2024_from_figures.ipynb"
nbf.write(nb, out)
print("wrote", out)
if "--no-exec" not in sys.argv:
    from nbconvert.preprocessors import ExecutePreprocessor
    nb = nbf.read(out, as_version=4)
    ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(HERE)}})
    nbf.write(nb, out)
    print("executed", out)
