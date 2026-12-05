"""Build (and optionally execute) validation/reproduce_gulec2024.ipynb.

    python validation/build_notebook.py            # build + execute
    python validation/build_notebook.py --no-exec  # build only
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
# Validation of LoopKin against Güleç (2024)

**Anchor paper:** Güleç, F. (2024). *Kinetic analysis of solid fuel combustion in chemical
looping for clean energy conversion.* Fuel 378, 132911.
[doi:10.1016/j.fuel.2024.132911](https://doi.org/10.1016/j.fuel.2024.132911)

The paper's raw TGA files are "available on request", so this notebook validates LoopKin
in four layers that do not need them:

| Part | What is checked | Evidence type |
|---|---|---|
| A | Isothermal-stage Arrhenius parameters (Table 4) | exact refit of published k(T) |
| B | Mechanism assignment from JMAK exponents (Table 5) | published m -> paper's conclusions |
| C | Mass-transfer flag on the non-isothermal stage (Table 3) | published Ea -> paper's conclusion |
| D | Full pipeline on synthetic runs shaped like the paper (stages, Coats-Redfern, R3, Arrhenius) | recovery of known parameters |
| E | Detection of mechanism changes (diffusion -> first order -> Avrami) | recovery of known mechanisms |
| F | Isoconversional methods and the multi-step (Ea vs alpha) check | recovery of known parameters |
| G | Chemical-looping layer: redox cycles, mass-transfer check | known synthetic fade |

**Next step (needs the group's data):** run Part D on the real files.  The pipeline call is
identical: `lk.analyze_clc_series(lk.read_many(files), arrhenius_model="R3")`.
""")

code(r"""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import loopkin as lk
from loopkin.reference import gulec2024 as G
from loopkin.synthetic import clc_run, Process, heating_rate_series, redox_cycles, TemperatureProgram, simulate
pd.set_option("display.precision", 4); pd.set_option("display.width", 140)
print("LoopKin", lk.__version__)
""")

# ------------------------------------------------------------------- Part A
md(r"""
## A. Isothermal stage: Arrhenius parameters (Table 4)

The paper fits $1-(1-\alpha)^{1/3} = k t$ (contracting sphere, R3) in the isothermal stage at
750-950 °C and then $\ln k = \ln k_0 - E_a/RT$. Refitting the printed rate constants with
`lk.arrhenius` should return the printed $E_a$, $k_0$ and $R^2$.
""")
code(r"""
rows = []
for phi in (0.5, 1.0, 2.0):
    r = lk.arrhenius(G.TEMPERATURES_C, G.TABLE4_K[phi])
    Ea_p, k0_p, r2_p = G.TABLE4_ARRHENIUS[phi]
    rows.append({"phi": phi, "Ea paper": Ea_p, "Ea LoopKin": r.Ea_kJ, "95% CI": f"{r.Ea_ci[0]/1e3:.0f}-{r.Ea_ci[1]/1e3:.0f}",
                 "dEa %": 100*(r.Ea_kJ-Ea_p)/Ea_p, "k0 paper": k0_p, "k0 LoopKin": r.A, "R2 paper": r2_p, "R2 LoopKin": r.r2})
tabA = pd.DataFrame(rows); tabA
""")
md(r"""
All three activation energies are reproduced within 0.4 %, and $R^2$ within 0.001. The
small differences come from the rate constants being printed to two significant figures.
LoopKin also reports the 95 % confidence interval, which the paper does not. With five
temperatures, $E_a$ is only known to between ±32 kJ/mol ($\phi$ = 1.0) and ±86 kJ/mol
($\phi$ = 0.5).

**Erratum found.** For $\phi = 1.0$ the printed $k$ at 900 °C is $3.3\times10^{-3}$ min⁻¹. That
value breaks the monotonic trend and gives:
""")
code(r"""
bad = lk.arrhenius(G.TEMPERATURES_C, G.TABLE4_K_AS_PRINTED_PHI1)
good = lk.arrhenius(G.TEMPERATURES_C, G.TABLE4_K[1.0])
print("as printed (3.3e-3):", bad.summary())
print("corrected  (3.3e-1):", good.summary())
print("paper:               Ea = 234.28 kJ/mol, k0 = 7.84e9 1/min, R2 = 0.994")
""")
md("Only $3.3\\times10^{-1}$ reproduces the paper's own $E_a$ and $R^2$, so it is a typesetting error. LoopKin's reference data use the corrected value.")
code(r"""
fig, ax = plt.subplots(figsize=(5.5, 4))
for phi, mk in zip((0.5, 1.0, 2.0), "osd"):
    r = lk.arrhenius(G.TEMPERATURES_C, G.TABLE4_K[phi])
    x = 1000/(np.array(G.TEMPERATURES_C)+273.15)
    ax.plot(x, np.log(G.TABLE4_K[phi]), mk, label=f"phi={phi}: Ea={r.Ea_kJ:.0f} kJ/mol")
    ax.plot(x, r.fit.predict(x/1000), "-", color=ax.lines[-1].get_color(), lw=1)
ax.set_xlabel("1000/T / K$^{-1}$"); ax.set_ylabel("ln k / min$^{-1}$"); ax.legend(fontsize=8)
ax.set_title("Table 4 refitted by LoopKin", fontsize=10); plt.tight_layout()
""")

# ------------------------------------------------------------------- Part B
md(r"""
## B. Mechanism from the JMAK exponent (Table 5)

The paper interprets the Avrami exponent $m$ of $\ln[-\ln(1-\alpha)] = \ln B + m\ln t$ with the
Hancock-Sharp ranges (diffusion 0.54-0.62, first order/phase boundary 1.00-1.24,
Avrami-Erofeev 2.00-3.00). `lk.classify_avrami_exponent` assigns each published $m$ to the
nearest band and flags values that lie between bands.
""")
code(r"""
t5 = G.table5_frame()
cls = t5["m"].apply(lk.classify_avrami_exponent)
t5["LoopKin mechanism"] = [c[0] for c in cls]
t5["inside band"] = [c[1] for c in cls]
display(t5.pivot(index="phi", columns="T_C", values="LoopKin mechanism"))
# published m; '*' = between Hancock-Sharp bands
t5["m flagged"] = t5["m"].map("{:.2f}".format) + t5["inside band"].map({True: "", False: " *"})
t5.pivot(index="phi", columns="T_C", values="m flagged")
""")
code(r"""
for where, claim in G.PAPER_MECHANISM_CONCLUSIONS:
    print(f"paper - {where}: {claim}")
""")
md(r"""
The classification reproduces every conclusion the paper states:

- diffusion control at 750 °C ($m$ = 0.39 at $\phi$ = 0.5, rising to 0.72 at $\phi$ = 2.0);
- first-order/phase-boundary control at 850-900 °C for $\phi$ = 1.0, and at 800-900 °C
  for $\phi$ = 2.0;
- Avrami-Erofeev behaviour at 950 °C.

Many published exponents (marked \*) lie *between* the Hancock-Sharp bands. LoopKin assigns
them to the nearest band but flags them (`inside band = False`) instead of silently
assigning them. For example, $\phi$ = 1.0 at 800 °C ($m$ = 0.95) is nearest to first order,
although the paper places that transition at 850-900 °C. These are the cases where the
mechanism is genuinely uncertain, which is the "honest uncertainty" the brief asks for.
""")

# ------------------------------------------------------------------- Part C
md(r"""
## C. Non-isothermal stage: mass-transfer flag (Table 3)

The paper concludes that at low oxygen excess ($\phi = 0.5$) fixed-carbon combustion is
limited by diffusion of the oxygen released from CuO. LoopKin flags apparent activation
energies below 25 kJ/mol as possibly transport-controlled, because gas diffusion
($D \propto T^{1.75}$) gives an apparent Ea of only ~5-15 kJ/mol.
""")
code(r"""
from loopkin.diagnostics import low_activation_energy
rows = []
for phi, d in G.TABLE3_STAGE2.items():
    for T, (Ea, k0, r2) in d.items():
        rows.append({"phi": phi, "T_iso": T, "Ea (Table 3)": Ea, "LoopKin flag": low_activation_energy(Ea).level})
pd.DataFrame(rows).pivot(index="phi", columns="T_iso", values="LoopKin flag")
""")
md("""
The flag fires only for $\\phi = 0.5$ at 750-800 °C (Ea ≈ 21 kJ/mol). That matches the
paper's independent conclusion, which it drew from the JMAK analysis, that this regime is
diffusion-limited.
""")

# ------------------------------------------------------------------- Part D
md(r"""
## D. Full pipeline on synthetic runs shaped like the paper

`loopkin.synthetic.clc_run` generates runs with the paper's temperature programme:

- dry at 110 °C;
- ramp at 500 °C/min to 750-950 °C;
- hold for 60 min.

Three parallel processes build the curve:

- **Stage 1 (volatiles + CuO):** first order, Ea = 119.82 kJ/mol from Table 3 ($\phi$ = 1.0),
  peaking at about 520 °C.
- **Stage 2:** first order, 150 kJ/mol, peaking near 700 °C.
- **Stage 3 (fixed carbon + O₂ from CuO):** R3, with Ea = 234.28 kJ/mol and
  $k_0$ = 7.84×10⁹ min⁻¹ from Table 4.

The runs are written to CSV and read back, so the loader is part of the test. Mass noise is
0.5 µg on a 1.2 mg mass loss. The pipeline must then find the three stages and recover the
generating parameters.
""")
code(r"""
import tempfile, pathlib
tmp = pathlib.Path(tempfile.mkdtemp())
files = []
for T in G.TEMPERATURES_C:
    run = clc_run(T, noise=0.0005, seed=T)
    f = tmp / f"clc_{T}C.csv"; run.to_csv(f); files.append(f)
mf = run.metadata["mf_mg"]          # in the lab: mass after the final air burn-off
runs = lk.read_many(files, metadata={"mf_mg": mf})
res = lk.analyze_clc_series(runs, arrhenius_model="R3")   # the paper's choice of model
res.stage_table()[["T_iso_C", "stage", "kind", "T_start_C", "T_end_C", "alpha_end", "T_at_max_rate_C"]]
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
lk.report.plot_stages(res.runs[0], axes[0]); lk.report.plot_stages(res.runs[-1], axes[1]); plt.tight_layout()
""")
md("""
Each run splits into a volatiles stage peaking at about 550 °C (paper: 450-580 °C, maximum
at about 560 °C), a second non-isothermal stage, and the isothermal stage. At 900-950 °C the
fixed-carbon reaction already starts during the ramp, and LoopKin reports it as an extra
non-isothermal stage. In the paper this shows up as Stage 2 taking a growing share of the
conversion at higher temperature (Table 2).
""")
code(r"""
nt = res.nonisothermal_table()
s1 = nt[nt.stage == "Stage 1"]
print(f"Stage 1 Coats-Redfern (first order): Ea = {s1.Ea_kJ_mol.mean():.1f} ± {s1.Ea_kJ_mol.std():.1f} kJ/mol "
      f"over 5 runs; generating value 119.82 (paper Table 3, phi = 1.0)")
s1[["T_iso_C", "Ea_kJ_mol", "Ea_ci_low", "Ea_ci_high", "R2"]]
""")
code(r"""
it = res.isothermal_table()
it["k true (Table 4 Arrhenius)"] = 7.84e9*np.exp(-234.28e3/(8.314462618*(it.T_iso_C+273.15)))
it["k paper (Table 4)"] = G.TABLE4_K[1.0]
it[["T_iso_C", "k_per_min", "k true (Table 4 Arrhenius)", "k paper (Table 4)", "R2", "best_model_AIC", "equivalent_models"]]
""")
code(r"""
print("LoopKin :", res.arrhenius.summary())
print("paper   : Ea = 234.28 kJ/mol, k0 = 7.84e+09 1/min, R2 = 0.994")
""")
md(r"""
R3 is chosen by the AIC ranking in every run, without being told, and $E_a$ is recovered
within 2 %. The small high bias comes from the "remaining" re-normalisation (the default):
at 900-950 °C part of stage 3 already happens in the ramp, so the hold is re-normalised to
a slightly different origin at each temperature.

**How α is defined matters.** The paper uses the global fractional reduction (Eq. 2) and
does not say whether it was re-normalised to the stage. LoopKin makes this explicit with
`iso_mode`:
""")
code(r"""
for mode in ("remaining", "global"):
    r = lk.analyze_clc_series(runs, arrhenius_model="R3", iso_mode=mode)
    print(f"iso_mode={mode:9s}: {r.arrhenius.summary()}")
""")
md(r"""
With the paper-style global α, $E_a$ comes back as 234.3 kJ/mol, exact to 0.1 kJ/mol.
When the earlier stages are complete, $1-\alpha_{global} = w_3(1-\alpha_3)$, so for R3:

$$g(\alpha_{global}) = \text{const} + w_3^{1/3}\,k\,t$$

The slope is k scaled by a constant factor, which leaves $E_a$ unchanged but lowers $k_0$
by $w_3^{1/3} \approx 0.93$: 7.29×10⁹ instead of 7.84×10⁹.

The re-normalised modes are better for *mechanism* ranking, because they restore the
true $g(\alpha)$ shape. The global mode is the right choice for comparing $E_a$, $k_0$ with
the paper. Always state the α definition when reporting $k_0$ (Section 5 of the brief).
""")
code(r"""
print(res.to_markdown()[:2500])
""")
md("The report always lists the diagnostics first. Here they correctly flag the Stage-2 Coats-Redfern fits as curved: that stage is cut off at the isothermal onset before it finishes, which is exactly why a single Stage-2 Ea should be read with care.")

# ------------------------------------------------------------------- Part E
md(r"""
## E. Detecting mechanism changes (the paper's main conclusion)

The paper concludes that fixed-carbon combustion moves from diffusion control at 750 °C
to first-order/phase-boundary control at higher temperature and oxygen excess, and to
Avrami-Erofeev behaviour at 950 °C. Here the isothermal stage is generated with exactly
that sequence:

- D4 at 750-850 °C;
- R3 at 900 °C;
- A2 at 950 °C.

Rate constants come from Table 4, $\phi$ = 0.5. LoopKin should recover the mechanism at
each temperature and warn that one Arrhenius line across a mechanism change is suspect.
""")
code(r"""
mech = {750: "D4", 800: "D4", 850: "D4", 900: "R3", 950: "A2"}
runs_e = []
for (T, model), k in zip(mech.items(), G.TABLE4_K[0.5]):
    prog = TemperatureProgram(T).hold(min(400, 3.0/k))
    runs_e.append(simulate([Process(model, k, 0.0)], prog, dt=prog.duration/1500, noise=0.0005, seed=T))
res_e = lk.analyze_isothermal(runs_e, model="R3")
tab = res_e.rate_table()[["T_C", "best_model_AIC", "equivalent_models", "jmak_m", "mechanism"]]
tab.insert(1, "true model", list(mech.values())); tab
""")
code(r"""
for d in res_e.diagnostics:
    if d.level != "ok": print(d)
""")
md("""
The AIC ranking finds the generating model at every temperature, and the JMAK exponents
(0.56 / 1.07 / 2.00) reproduce the diffusion → first order → Avrami sequence. Two
diagnostics also tell the user that a single Arrhenius line across these temperatures
would be meaningless:

- the Arrhenius-curvature check (the apparent Ea collapses at high temperature);
- the isoconversional Ea(α) check, which fails.
""")

# ------------------------------------------------------------------- Part F
md(r"""
## F. Isoconversional methods and the multi-step check

Friedman, KAS and OFW are run on linear-heating runs at 2-20 K/min. The first case is a
single-step F1 process (E = 150 kJ/mol). The second has two parallel steps (120 and
220 kJ/mol), which must trigger the ICTAC multi-step warning.
""")
code(r"""
single = heating_rate_series([Process("F1", 1e13, 150e3)], [2, 5, 10, 20], T_start=100, T_end=700, noise=0.0005, seed=0)
multi = heating_rate_series([Process("F1", 1e10, 120e3, 0.5), Process("F1", 1e14, 220e3, 0.5)], [2, 5, 10, 20], T_start=200, T_end=1000, seed=0)
r1, r2 = lk.analyze_nonisothermal(single), lk.analyze_nonisothermal(multi)
display(r1.summary()); display(r2.summary())
for d in r2.diagnostics[:1]: print(d)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
lk.report.plot_ea_alpha([r1.friedman, r1.kas, r1.ofw], ax[0]); ax[0].axhline(150, ls=":", c="k"); ax[0].set_title("single step (150 kJ/mol)", fontsize=9)
lk.report.plot_ea_alpha([r2.friedman, r2.kas, r2.ofw], ax[1]); ax[1].set_title("two parallel steps (120 + 220)", fontsize=9); plt.tight_layout()
""")

# ------------------------------------------------------------------- Part G
md(r"""
## G. Chemical-looping layer: redox cycles and mass transfer

The redox run here has ten cycles of a CuO/Cu₂O carrier, with 1.5 % capacity loss and 2 %
rate loss per cycle.
""")
code(r"""
cyc = lk.analyze_cycles(redox_cycles(10, fade_per_cycle=0.015, noise=0.0005, seed=4),
                        theoretical_capacity=lk.OXYGEN_CAPACITY["CuO/Cu2O"])
for t in cyc.trends: print(t)
for d in cyc.diagnostics: print(d)
cyc.performance.query("step == 'reduction'")[["cycle", "R_OC", "utilisation", "max_rate_pct_min", "t50_min"]].head()
""")
code(r"""
from loopkin import diagnostics as dg
# re-oxidation of a 50 mg Cu-based carrier in air at 900 °C, 10 mm x 4 mm crucible
print(dg.external_mass_transfer(rate_mg_min=6.0, T_C=900))
# repeat runs at different sample masses: the specific rate should not change
print(dg.invariance({5: 0.42, 10: 0.35, 20: 0.24}, "sample mass"))
""")

# ------------------------------------------------------------------- summary
md(r"""
## Summary

| Check | Result |
|---|---|
| Table 4 Ea (three $\phi$) | reproduced within 0.4 %, $R^2$ within 0.001 |
| Table 4 erratum | $k$(900 °C, $\phi$=1) = 3.3×10⁻¹, not 3.3×10⁻³ |
| Table 5 mechanisms | all of the paper's stated conclusions reproduced; between-band exponents flagged |
| Table 3 Stage-2, $\phi$=0.5 | low-Ea flag agrees with the paper's diffusion-control conclusion |
| Synthetic paper-shaped runs | stages found; R3 chosen in every run; Ea(stage 3) within 2 % (exact with paper-style global α); Ea(stage 1) within 6 % |
| Mechanism changes | generating model recovered at each temperature; mechanism change reported |
| Isoconversional | single step: all three methods within 3 %; multi-step correctly flagged |

**Still to do with real data:**

1. Run Part D on the group's raw files and compare with Tables 2-5. Check $M_f$ (the
   air burn-off mass) first.
2. Test on a second, independent published dataset.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = HERE / "reproduce_gulec2024.ipynb"
nbf.write(nb, out)
print("wrote", out)

if "--no-exec" not in sys.argv:
    from nbconvert.preprocessors import ExecutePreprocessor
    nb = nbf.read(out, as_version=4)
    ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(HERE)}})
    nbf.write(nb, out)
    print("executed", out)
