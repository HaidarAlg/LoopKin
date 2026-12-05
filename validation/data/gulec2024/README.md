# Data recovered from Güleç (2024)

These files are derived from the figures of:

> Güleç, F. (2024). *Kinetic analysis of solid fuel combustion in chemical looping for clean
> energy conversion.* Fuel 378, 132911. https://doi.org/10.1016/j.fuel.2024.132911

The article is open access under the **Creative Commons Attribution 4.0** licence
(CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). The data are redistributed here
under the same licence, with attribution to the original author.

**Changes made:** the plotted series were read from the vector graphics of the published PDF
with `validation/extract_gulec2024_figures.py`. Axes were calibrated from their tick marks.
No values were edited, except for the φ = 1.0 / 950 °C run, as noted below.

| Folder | Source | Columns |
|---|---|---|
| `fig1_runs/` | Fig. 1a/c/e (solid = weight, dashed = temperature) | `time_min, temperature_C, weight_pct` |
| `fig2_alpha/` | Fig. 2a–c | `time_min, alpha` |
| `fig4_coats_redfern/` | Fig. 4 (markers) | `inv_RT` (mol/J), `y` = ln[−ln(1−x)/T²] |
| `fig5_r3/` | Fig. 5a–c (markers) | `time_min, g_R3` = 1−(1−X)^(1/3) |

**Notes**

- The spreadsheet charts embed the whole series, including points outside the visible axis
  range. The Fig. 1 runs therefore cover the full isothermal hold: 20 min at 900–950 °C, and
  up to 150 min at 750 °C.
- The Fig. 1c 950 °C weight curve (φ = 1.0) is identical to the φ = 0.5 curve of Fig. 1a
  and inconsistent with Fig. 2b. `loopkin.reference.gulec2024.figure_run(1.0, 950)` rebuilds
  that run from the Fig. 2b conversion instead.
- These are the data *as plotted*, not the instrument files. The resolution is that of the
  charts (≈0.008 min, ≈0.01 wt %, ≈0.1 °C).
