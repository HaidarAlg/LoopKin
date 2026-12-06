# LoopKin

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24852523.svg)](https://doi.org/10.5281/zenodo.24852523)
[![tests](https://github.com/HaidarAlg/LoopKin/actions/workflows/tests.yml/badge.svg)](https://github.com/HaidarAlg/LoopKin/actions/workflows/tests.yml)

**Kinetic analysis of TGA data from chemical-looping and CO₂-capture experiments.**

LoopKin takes raw thermogravimetric (TGA) exports and converts them to extent of
reaction α. It then fits solid-state kinetic models and isoconversional methods, and
reports the activation energy, pre-exponential factor and most likely reaction mechanism,
always with confidence intervals and diagnostics. On top of standard kinetics it adds a
chemical-looping layer:

- splitting multi-stage combustion runs and multi-cycle redox runs;
- tracking carrier performance across cycles;
- detecting changes of controlling mechanism;
- flagging results that mass transfer, rather than chemistry, may control.

The tool is validated against Güleç, F. (2024), *Kinetic analysis of solid fuel combustion
in chemical looping for clean energy conversion*, Fuel 378, 132911
([doi:10.1016/j.fuel.2024.132911](https://doi.org/10.1016/j.fuel.2024.132911)). See
[`validation/reproduce_gulec2024.ipynb`](validation/reproduce_gulec2024.ipynb).

```
Load ──► Clean ──► Segment ──► Convert to α ──► Fit ──► Diagnose ──► Report
io        clean     segment     conversion       isothermal   diagnostics  report
                    cycles                       nonisothermal
```

## Install

```bash
pip install -e .            # from a clone of this repository
pip install -e ".[dev]"     # + pytest and notebook tools
```

It requires Python ≥ 3.9 with numpy, scipy, pandas and matplotlib.

### Container

A ready-to-run image is published to the GitHub Container Registry for every release, so no Python setup is needed:

```bash
docker run --rm ghcr.io/haidaralg/loopkin --version
docker run --rm -v "$PWD:/data" ghcr.io/haidaralg/loopkin demo --out demo/
docker run --rm -v "$PWD:/data" ghcr.io/haidaralg/loopkin clc runs/*.csv --model R3 --mf 18.8 --out report/
```

The working directory is mounted at `/data`, so input files and the report folder are read and written there.
Pin a version with a tag such as `ghcr.io/haidaralg/loopkin:0.1.1`.

## Quick start

### Command line

```bash
loopkin demo --out demo/                         # synthetic Güleç-like data set, full report
loopkin clc  runs/*.csv --model R3 --mf 18.8 --out report/
loopkin iso  iso_700.csv iso_750.csv iso_800.csv --out report/
loopkin noniso b2.csv b5.csv b10.csv b20.csv --betas 2 5 10 20
loopkin cycles redox.csv --capacity 0.1006
```

`clc` writes the following to the output folder:

- `report.md`, with diagnostics first;
- CSV tables shaped like Tables 2–5 of the anchor paper;
- figures: stages, isothermal fits with residuals, the Arrhenius plot, and Ea vs α.

### Python

```python
import loopkin as lk

runs = lk.read_many(["CuO_coal_750C.csv", "CuO_coal_800C.csv", "CuO_coal_850C.csv"],
                    metadata={"mf_mg": 18.8})          # mass after the final air burn-off
res = lk.analyze_clc_series(runs, arrhenius_model="R3")

print(res.arrhenius.summary())      # Ea with 95 % CI, k0, R2
res.stage_table()                   # stage temperature ranges, conversion, max rates
res.nonisothermal_table()           # Coats-Redfern per non-isothermal stage
res.isothermal_table()              # k(T) of the isothermal stage, best model per run
res.jmak_table()                    # Avrami exponent -> mechanism (Hancock-Sharp)
for d in res.all_diagnostics():
    print(d)
res.save("report/")
```

The lower-level building blocks can be combined freely:

```python
run = lk.read_tga("run.txt")                         # TRIOS / Proteus / STARe / CSV
run = lk.subtract_blank(run, lk.read_tga("blank.txt"))
conv = lk.fractional_reduction(run, mf=18.8)          # Güleç 2024 Eq. 2
stages = lk.detect_stages(run, conv)                  # DTG peaks + isothermal onset
ranking = lk.rank_models(conv.subset(stages[-1].mask(len(conv.alpha))))
ranking.table()                                       # k, R2, AIC, dAIC per model
```

## What is in the box

| Module | Contents |
|---|---|
| `io` | Reader with auto-detection of columns and units (s/min/h, °C/K, mg/g/µg/%). Handles TRIOS-style preambles, NETZSCH `##` headers with `;` and decimal commas, and optional gas-label columns. |
| `clean` | Blank subtraction, linear buoyancy correction, resampling, Savitzky–Golay smoothing, and derivatives that work on non-uniform time grids. |
| `conversion` | Fractional reduction and oxidation (Güleç Eqs. 1–3), conversion based on oxygen-carrier capacity (`OXYGEN_CAPACITY` for CuO/Cu₂O, Fe₂O₃/Fe₃O₄, Mn₂O₃/Mn₃O₄ …), and per-stage re-normalisation (`global` / `stage` / `remaining`). |
| `models` | F1, F2, R2, R3, D1, D2, D3, D4, A1.5, A2, A3 and P2 (any Avrami n), each with f(α), g(α) and an exact inverse of g. |
| `segment` | Isothermal and ramp segments, removal of the drying hold, and kinetic stages from DTG peaks on a temperature grid (or fixed boundaries in °C). |
| `isothermal` | g(α) = kt fits with SE and R², model ranking by AIC in α-space with sets of statistically equivalent models, Arrhenius with 95 % CI, JMAK with Hancock–Sharp classification, and the local Avrami exponent m(α). |
| `nonisothermal` | Coats–Redfern (any model), Friedman, KAS, OFW, and the isothermal isoconversional method, each Eα with a 95 % CI. |
| `cycles` | Splitting into redox steps (by gas column or by sign of dm/dt), capacity R_OC, utilisation, rates and t50/t90 per cycle, and fade trends with CIs. |
| `diagnostics` | Ea(α) variation (ICTAC 10–20 % rule), low apparent Ea, linearity of the fitted plot, model ambiguity, Arrhenius curvature, sample-mass/flow invariance, the Stefan-tube transport limit of the crucible, the chemical/transport resistance split, and a warning when Mf is unknown. |
| `synthetic` | Exact simulation of any combination of models and temperature programmes, chemical-looping combustion (CLC) runs shaped like Güleç (2024), and redox cycles with fade. |
| `reference.gulec2024` | Tables 2–5 of the anchor paper, loaders for the recovered figure data (`figure_runs(phi)` and others), and `FINDINGS`. |

## Trustworthiness by design

Fitting always returns a number, so LoopKin always reports *why the number may be wrong*.
Every analysis attaches diagnostics, and reports list them first:

- **Ea(α) check** (ICTAC): if Eα varies by more than 10 % (warning) or 20 % (fail) across
  α, the process is multi-step and a single model-fitted Ea is not meaningful.
- **Model discrimination**: models are ranked by AIC on α(t). Reporting a single "best"
  R² is avoided; if several models are within ΔAIC < 2, LoopKin says the mechanism is
  undetermined.
- **Linearity check**: compares the slope (Ea or k) of the first and second halves of a
  linearised plot. A curved plot with R² = 0.99 is still a wrong model.
- **Mass transfer**: three independent checks:
  - a low apparent Ea (below 25 kJ/mol);
  - Arrhenius bending at high temperature;
  - the observed gas demand compared with the diffusion limit through the crucible.

  It also recommends sample-mass and gas-flow invariance tests (`diagnostics.invariance`).
- **Mf warning**: if the final mass is not supplied and the run is still reacting at the
  end, α is overestimated. This mistake is easy to make with real data and leads to biased
  kinetics.

## Validation

### 1. On the paper's own curves

See [`validation/gulec2024_from_figures.ipynb`](validation/gulec2024_from_figures.ipynb).

The figures of Güleç (2024) are vector graphics exported from spreadsheet charts, so
[`validation/extract_gulec2024_figures.py`](validation/extract_gulec2024_figures.py) recovers
every plotted point exactly, including the parts hidden outside the axes. That gives:

- 15 complete runs (time, temperature, weight %);
- the paper's α(t);
- the points the paper actually fitted.

The derived data are in `validation/data/gulec2024/` (CC BY 4.0, attributed). Results:

| Check | Result |
|---|---|
| Table 4 from the full pipeline on the recovered raw curves | Ea 225.5 / 235.7 / 261.2 vs 226.0 / 234.3 / 261.2 kJ/mol (φ = 0.5 / 1 / 2); k at 800–950 °C within 7 % for all 12 runs |
| Table 3, Stage 2 (15 runs), refit of the plotted Coats–Redfern points | exact (Ea to 0.1 kJ/mol, R²) |
| Table 5, JMAK mechanism class | 14 of 15 runs agree |
| Table 2, automatic stage detection | volatiles stage peaking at 525–546 °C (paper: 450–580 °C); α at isothermal onset close to Table 2 |
| Diagnostics on real data | 28/30 Coats–Redfern plots curved; window-dependent k at 750 °C; Ea(α) not constant at φ = 0.5, 1.0 |

The validation found four inconsistencies in the paper, listed in
`loopkin.reference.gulec2024.FINDINGS`:

- the Table 4 typo;
- a duplicated weight curve in Fig. 1c;
- Table 4's 750 °C values come from a longer fit window than the one plotted in Fig. 5;
- the Fig. 4 legend equations are mislabelled.

### 2. On the published tables and synthetic data

See [`validation/reproduce_gulec2024.ipynb`](validation/reproduce_gulec2024.ipynb).

| Check | Result |
|---|---|
| Table 4 refit from the printed k(T) | Ea within 0.4 %, R² within 0.001 |
| Table 5 exponents → mechanism | every stated conclusion reproduced |
| Synthetic paper-shaped runs (CSV round trip, noise) | R3 chosen in every run; stage-3 Ea within 2 % |
| Mechanism change D4 → R3 → A2 | correct model at each temperature; curvature and Ea(α) checks fire |
| Friedman / KAS / OFW, single step | within 3 %; a two-step case is flagged as multi-step |

### 3. Mass-transfer diagnostics vs Hu et al. (2016)

Hu et al. (2016) is reference [4] of the brief: Applied Energy 161, 92–100, CC BY 4.0. Its
Stefan-tube treatment of the crucible and its resistance split, 1/rate = 1/(k(1−X)) + 1/k_mt,
are implemented as `stefan_tube_flux`, `max_external_rate`, `bulk_mole_fraction` and
`resistance_split`. For the paper's crucible and conditions, LoopKin gives the same verdict:
external transfer is "significant but not overwhelming".

**Still to do:**

- **ICTAC 2000 benchmark data.** Not available online (the record holds metadata only); obtain
  them through the library or the ICTAC Kinetics Committee.
- **A public raw TGA dataset for CuO carriers.** None found on Zenodo, Mendeley Data or figshare.
- **The group's instrument files.** The pipeline call is the same.

The test suite (`pytest`, 93 tests) covers all of the above.

## Notes on method choices

- **α definition**: the default for CLC runs is Güleç Eq. 2, x_R = (M0 − Mt)/(M0 − Mf),
  with M0 taken after drying. Supply **Mf**, the mass of the fully converted sample (in the
  paper, after the air burn-off).
- **Within-stage α**: non-isothermal stages are re-normalised to their own extent
  (`cr_mode="stage"`). The isothermal stage is re-normalised to the remaining conversion
  (`iso_mode="remaining"`), which restores the shape of g(α) for mechanism ranking. Use
  `iso_mode="global"` to compare k0 with the paper; Ea is the same either way, see the
  validation notebook.
- **Reproducing a paper's choices.** `analyze_clc_series` takes three emulation options:
  - `iso_t_window`: a fit window per temperature;
  - `jmak_t_origin="run"`: measure JMAK time from t = 0 of the file instead of the isothermal
    onset (m depends strongly on this);
  - `iso_mode="global"`: use the global α.
- **Coats–Redfern A** is returned in both s⁻¹ and min⁻¹, using the measured heating rate
  unless `beta` is given.
- With a single heating rate, model fitting cannot separate Ea from f(α) (kinetic
  compensation). Use several heating rates and the isoconversional methods whenever
  possible.

## Contributing

Bug reports, data files that break the reader, new methods and validation datasets are
welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Citing

Please cite the software, [doi:10.5281/zenodo.24852523](https://doi.org/10.5281/zenodo.24852523)
(this DOI covers all versions; Zenodo mints a version DOI for each release, see `CITATION.cff`),
and the anchor paper.

## License

MIT, see `LICENSE`.
