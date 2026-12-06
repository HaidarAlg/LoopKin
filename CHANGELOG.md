# Changelog

## 0.1.1 — 2026-12-06

- Container image `ghcr.io/haidaralg/loopkin`, built, smoke-tested and published by CI on every release.
- Author metadata corrected to Haidar Algifari (package, licence, citation, Zenodo and paper).

- Added `CONTRIBUTING.md` (issue reports, development setup, testing, code conventions,
  adding models and validation data).
- JOSS paper draft in `paper/`, built to PDF by CI.

## 0.1.0 — 2026-12-05

First public release.

- **Validation on the paper's own curves.** `validation/extract_gulec2024_figures.py`
  recovers the exact chart data from the vector figures of Güleç (2024): 15 full runs, α(t),
  and the fitted Coats–Redfern and R3 points. A new notebook,
  `validation/gulec2024_from_figures.ipynb`, reproduces Tables 3–5 from them, including
  Table 4 Ea within 1.4 kJ/mol through the full pipeline. Four inconsistencies in the paper
  are documented in `reference.gulec2024.FINDINGS`.
- Isothermal onset detection is now robust to furnace overshoot: it uses the hold's median
  temperature, not the run maximum.
- The default stage-detection prominence is lowered from 5 % to 2 %. Small volatiles peaks
  next to a large char peak are now found.
- New options in `analyze_clc_run` / `analyze_clc_series`: `iso_t_window` (an explicit fit
  window per temperature) and `jmak_t_origin` (`"onset"` or `"run"`).
- Mass-transfer diagnostics now follow Hu et al. (2016): the Stefan-tube flux
  (`stefan_tube_flux`, `max_external_rate`, with a surface mole fraction for O₂ release),
  purge dilution (`bulk_mole_fraction`), and the chemical/transport resistance split
  (`resistance_split`). `synthetic.transfer_limited_run` is new.
- Loader for TRIOS, Proteus, STARe and CSV exports with unit detection; blank/buoyancy
  correction; smoothing; derivatives on non-uniform grids.
- α definitions from Güleç (2024) Eqs. 1–3, plus oxygen-carrier capacity forms.
- Twelve solid-state models (F1, F2, R2, R3, D1–D4, A1.5, A2, A3, P2).
- Isothermal model ranking (R², AIC, equivalent-model sets), Arrhenius with CIs, and JMAK
  with Hancock–Sharp classification.
- Coats–Redfern, Friedman, KAS, OFW and isothermal isoconversional methods.
- Stage detection for chemical-looping combustion runs; redox-cycle splitting and
  performance trends.
- Diagnostics: Ea(α), linearity, model ambiguity, low Ea, Arrhenius curvature,
  invariance, external mass transfer, and unknown Mf.
- CLI (`loopkin clc | iso | noniso | cycles | demo`), markdown/CSV/figure reports.
- Validation notebook reproducing Tables 3–5 of Güleç (2024). It also finds a typesetting
  error in Table 4: k(900 °C, φ = 1) should be 3.3×10⁻¹.
