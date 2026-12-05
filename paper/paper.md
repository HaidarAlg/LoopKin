---
title: 'LoopKin: kinetic analysis of thermogravimetric data from chemical-looping and CO2-capture experiments'
tags:
  - Python
  - thermogravimetric analysis
  - solid-state kinetics
  - chemical looping
  - oxygen carriers
  - isoconversional methods
authors:
  - name: H. Al-Musawi            # TODO: full given name(s) as they should appear
    orcid: 0000-0000-0000-0000    # TODO: your ORCID iD
    affiliation: 1
affiliations:
  - name: TODO Department, University, Country   # TODO
    index: 1
date: 5 December 2026
bibliography: paper.bib
---

# Summary

Thermogravimetric analysis (TGA) records the mass of a sample while its temperature and
surrounding gas are controlled. In chemical looping, a metal oxide "oxygen carrier" is
cycled between a fuel and air, and TGA is the standard way to measure how fast the carrier
gives up and takes back oxygen [@Adanez2012]. Turning a TGA trace into kinetic parameters
involves several steps. The mass signal is converted to an extent of reaction $\alpha$, and
a rate law $d\alpha/dt = A\exp(-E_a/RT)f(\alpha)$ is fitted with solid-state reaction models
or model-free (isoconversional) methods [@Vyazovkin2011; @Khawam2006]. The result is an
activation energy $E_a$, a pre-exponential factor $A$ and a likely mechanism.

LoopKin is a Python package that performs this whole chain, from a raw instrument export to
a report:

- loading and cleaning the data;
- splitting the run into stages, steps or cycles;
- converting to $\alpha$;
- fitting models;
- diagnosing the fit;
- reporting.

Every kinetic result carries confidence intervals and a list of diagnostics. The diagnostics
state when the number should not be trusted: for example when the process is multi-step,
when several mechanisms fit equally well, or when gas transport rather than chemistry
probably limits the measured rate. LoopKin is built on NumPy, SciPy, pandas and Matplotlib
[@Harris2020; @Virtanen2020; @McKinney2010; @Hunter2007]. It can be used from Python or
from a command-line interface (`loopkin clc | iso | noniso | cycles`).

# Statement of need

Most TGA laboratories still extract kinetics in spreadsheets or with commercial packages.
That work is slow, hard to reproduce, and makes it easy to report a well-fitting but
meaningless parameter. Model fitting always returns a number: a curved Coats–Redfern plot
can still have $R^2 > 0.95$, and a single heating rate cannot separate $E_a$ from
$f(\alpha)$ [@Vyazovkin2011].

Chemical-looping experiments make this harder in three ways.

1. **Mixed temperature programmes.** A single run often contains a drying hold, one or more
   non-isothermal stages and an isothermal stage. Solid-fuel experiments such as
   @Gulec2024 show this structure, and each part needs a different analysis.
2. **Redox cycles.** Carriers are tested over many reduction/oxidation cycles, and their
   capacity and rate are tracked as they degrade.
3. **Mass transfer.** Oxygen carriers react fast enough that external mass transfer in the
   crucible can control the measured rate. Unless that is detected, the fitted parameters
   describe the instrument, not the material [@Hu2016].

LoopKin is aimed at experimental groups working on oxygen carriers, CO2 sorbents and
solid-fuel chemical looping. It gives them a scripted, tested and citable route from raw
files to kinetic parameters. Its diagnostics follow the ICTAC Kinetics Committee
recommendations [@Vyazovkin2011; @Vyazovkin2014].

# State of the field

Commercial packages such as NETZSCH Kinetics Neo and AKTS-Thermokinetics offer extensive
model-based and model-free kinetics but are closed and licensed. Open tools include:

- THINKS, a GPL-licensed suite of thermokinetic applications [@THINKS];
- pICNIK, a Python package for isoconversional computations on non-isothermal runs, covering
  the Friedman, KAS, OFW and Vyazovkin methods [@pICNIK];
- Pkynetics, a Python library covering model-free and model-fitting methods together with
  DSC and dilatometry [@Pkynetics].

These tools target the general problem of a series of non-isothermal runs at several heating
rates. None of them handles the parts that dominate chemical-looping analysis:

- automatic segmentation of a mixed ramp/isothermal run into kinetic stages;
- the reduction-based $\alpha$ definitions used for carriers and fuels;
- splitting of multi-cycle redox runs with per-cycle performance trends;
- a quantitative check of the crucible's external mass-transfer limit.

We considered contributing these features to an existing package. However, the
chemical-looping layer needs a data model for whole runs (segments, stages, cycles, gas
labels) and diagnostics attached to every result, and these choices shape the whole API, not
one function. LoopKin therefore implements the standard methods itself, compactly, and
concentrates its novelty in the looping layer and the diagnostics. Its outputs are plain
pandas tables, so results can be cross-checked against the tools above.

# Software design

LoopKin is a set of small modules that mirror the analysis pipeline:

- `io`: readers that auto-detect columns and units, including TRIOS-, Proteus- and
  STARe-style exports;
- `clean`: blank and buoyancy correction, smoothing, and derivatives on non-uniform grids;
- `segment` and `cycles`: isothermal and ramp segments, DTG-peak stages, and redox steps;
- `conversion`: the $\alpha$ definitions;
- `models`: twelve solid-state models, each with $f$, $g$ and an exact $g^{-1}$;
- `isothermal` and `nonisothermal`: model fitting, Arrhenius, JMAK/Hancock–Sharp
  [@Avrami1939; @Hancock1972], Coats–Redfern [@Coats1964], Friedman [@Friedman1964], KAS
  [@Akahira1971] and OFW [@Ozawa1965; @Flynn1966];
- `diagnostics` and `report`.

Each stage passes a plain dataclass (`TGARun`, `Conversion`, `Stage`, `RedoxStep`) to the
next, so users can enter or leave the pipeline at any point. High-level functions, such as
`analyze_clc_series`, compose these building blocks for common experiments.

Three design decisions follow from the goal of avoiding confident but wrong answers.

**Diagnostics are part of every result.** Every analysis object carries a list of
diagnostics with levels (`info`, `warning`, `fail`), and reports print them before the
numbers. The checks are:

- the variation of the isoconversional $E_\alpha$ (the ICTAC 10–20 % rule);
- linearity of the linearised plot, comparing the slopes of its two halves;
- model ambiguity, where models within $\Delta$AIC < 2 [@Akaike1974] are reported as
  indistinguishable;
- Arrhenius curvature, and a low apparent $E_a$;
- a warning when the final mass $M_f$ is unknown.

**Models are ranked in $\alpha$-space.** Each model's $g(\alpha)=kt$ fit is converted back to
$\alpha(t)$ through the exact inverse $g^{-1}$, and the models are compared by AIC on the
same observations. Comparing $R^2$ across different linearisations, as is common practice,
compares fits to different transformed data.

**Mass transfer is checked with a physical model, not only with heuristics.** Following
@Hu2016, the crucible is treated as a Stefan tube. Its maximum gas flux, together with purge
dilution and temperature-dependent diffusivity, gives an upper bound on the observable rate.
A resistance-in-series split, $1/r = 1/(k_\mathrm{chem}(1-X)) + 1/k_\mathrm{mt}$, estimates
how much of the measured rate the transport resistance controls.

A `synthetic` module simulates any combination of models and temperature programmes exactly
in $g$-space. The 93 tests use it to check that each method recovers known parameters, and
that each diagnostic fires when, and only when, it should.

# Validation and research impact statement

LoopKin was validated against the three-stage kinetic analysis of coal combustion with a
CuO carrier by @Gulec2024 (CC BY 4.0). Because the figures in that article are vector
graphics, a script in the repository recovers the plotted data exactly: 15 complete runs
and the points the paper fitted.

Run through LoopKin's full pipeline, these data reproduce the isothermal-stage activation
energies of the paper's Table 4: 225.5 / 235.7 / 261.2 kJ mol$^{-1}$, against the published
226.0 / 234.3 / 261.2 kJ mol$^{-1}$ for oxygen-carrier ratios $\phi$ = 0.5 / 1 / 2. Rate
constants at 800–950 °C agree within 7 %.

- **Table 3, stage 2:** the Coats–Redfern parameters are reproduced exactly from the
  plotted points.
- **Table 5:** the JMAK mechanism class agrees in 14 of 15 runs.
- **Diagnostics:** LoopKin flags 28 of the 30 Coats–Redfern plots behind Table 3 as curved,
  and shows that a single $E_\alpha$ is not supported at $\phi$ = 0.5 and 1.
- **Inconsistencies found:** the validation exposed four inconsistencies in the article,
  including a misprinted rate constant and a duplicated weight curve. They are documented
  in the package (`loopkin.reference.gulec2024.FINDINGS`).

For the crucible and conditions of @Hu2016, LoopKin's transport bound puts the observed
oxygen-release rate at about 37 % of the external limit. It issues a warning, which matches
that paper's conclusion that external mass transfer was significant but did not dominate.

The validation notebooks run in continuous integration. Releases are archived on Zenodo
[@LoopKin].

<!-- TODO (required by JOSS, "specific, not aspirational"): add realised research use, e.g.
the group projects, theses or papers in which LoopKin produced the kinetic analysis, and
any external users. JOSS desk-rejects submissions without evidence of research use. -->

# AI usage disclosure

<!-- TODO: JOSS requires the tools and versions, where they were used, the nature and scope
of assistance, and confirmation that humans reviewed and validated the outputs and made
the core design decisions. The draft below states what is known; edit it so that it is
accurate before submission. -->

Generative AI (Claude Opus 5.5, Anthropic, used through Claude Code) was used extensively:
it wrote most of the source code, tests, validation notebooks, figure-extraction script and
documentation, and drafted this paper, working from a project brief written by the author.
The author specified the scope, the methods and the validation targets. Correctness was
checked against known parameters on synthetic data, against the published results of
@Gulec2024 and @Hu2016, and by the author's review of [TODO: describe what you reviewed
and re-derived yourself].

# Acknowledgements

<!-- TODO: funding sources (JOSS requires acknowledging financial support) and people. -->

We thank Fatih Güleç for publishing the anchor study under an open licence.

# References
