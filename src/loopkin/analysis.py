"""High-level pipelines: Load -> Clean -> Segment -> Convert -> Fit -> Diagnose.

* :func:`analyze_clc_series` - multi-stage chemical-looping combustion runs at
  several isothermal temperatures (the Güleç 2024 workflow).
* :func:`analyze_isothermal` - a series of isothermal runs.
* :func:`analyze_nonisothermal` - linear-heating runs at several heating rates.
* :func:`analyze_cycles` - a multi-cycle redox run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import diagnostics as dg
from .conversion import Conversion, fractional_reduction, mass_loss_conversion, renormalise
from .cycles import CycleTrend, cycle_performance, cycle_trend, split_redox
from .io import TGARun
from .isothermal import (ArrheniusResult, JMAKResult, ModelRanking, arrhenius, jmak,
                         local_avrami_exponent, rank_models)
from .models import DEFAULT_MODELS
from .nonisothermal import (DEFAULT_ALPHAS, CoatsRedfernResult, coats_redfern,
                            coats_redfern_models, friedman, isothermal_isoconversional, kas,
                            ofw)
from .segment import Stage, detect_stages, isothermal_onset, stages_table

ConversionFn = Callable[[TGARun], Conversion]


def _default_clc_conversion(run: TGARun) -> Conversion:
    """Güleç (2024) Eq. 2 with M0 = mass at the end of drying and Mf from
    metadata (``mf_mg``) or the minimum mass."""
    from .segment import kinetic_start
    i0 = kinetic_start(run)
    return fractional_reduction(run, m0=run.mass[i0], mf=run.metadata.get("mf_mg"))


def _consensus_model(rankings: Sequence[ModelRanking]) -> str:
    total: Dict[str, float] = {}
    for r in rankings:
        best = r.best.aic
        for f in r.fits:
            total[f.model.code] = total.get(f.model.code, 0.0) + (f.aic - best)
    return min(total, key=total.get)


# ===========================================================================
# chemical-looping combustion series
# ===========================================================================
@dataclass
class CLCRunResult:
    name: str
    T_iso: float
    run: TGARun
    conversion: Conversion
    stages: List[Stage]
    coats_redfern: Dict[str, CoatsRedfernResult]
    coats_redfern_models: Dict[str, pd.DataFrame]
    iso_conversion: Optional[Conversion]
    iso_ranking: Optional[ModelRanking]
    jmak: Optional[JMAKResult]
    t_iso: Optional[float]
    diagnostics: List[dg.Diagnostic] = field(default_factory=list)


@dataclass
class CLCSeriesResult:
    runs: List[CLCRunResult]
    arrhenius_model: str
    arrhenius: Optional[ArrheniusResult]
    arrhenius_by_model: pd.DataFrame
    isoconversional: Optional[pd.DataFrame]
    diagnostics: List[dg.Diagnostic]
    settings: dict

    # ---- tables shaped like the paper -------------------------------------
    def stage_table(self) -> pd.DataFrame:
        """Stage ranges, conversion and max rates (cf. Güleç 2024 Table 2)."""
        frames = []
        for r in self.runs:
            df = stages_table(r.stages)
            df.insert(0, "T_iso_C", r.T_iso)
            frames.append(df)
        return pd.concat(frames, ignore_index=True)

    def nonisothermal_table(self) -> pd.DataFrame:
        """Coats-Redfern results per non-isothermal stage (cf. Table 3)."""
        rows = []
        for r in self.runs:
            for st, cr in r.coats_redfern.items():
                d = cr.as_dict()
                d.update({"T_iso_C": r.T_iso, "stage": st})
                rows.append(d)
        cols = ["T_iso_C", "stage", "model", "Ea_kJ_mol", "Ea_ci_low", "Ea_ci_high",
                "A_per_s", "R2", "durbin_watson", "beta_K_min", "T_start_C", "T_end_C"]
        return pd.DataFrame(rows)[cols] if rows else pd.DataFrame(columns=cols)

    def isothermal_table(self) -> pd.DataFrame:
        """Rate constant of the isothermal stage per temperature (cf. Table 4)."""
        rows = []
        for r in self.runs:
            if r.iso_ranking is None:
                continue
            fit = next(f for f in r.iso_ranking.fits if f.model.code == self.arrhenius_model)
            rows.append({"T_iso_C": r.T_iso, "model": self.arrhenius_model, "k_per_min": fit.k,
                         "k_se": fit.k_se, "R2": fit.r2_linear,
                         "best_model_AIC": r.iso_ranking.best.model.code,
                         "equivalent_models": ", ".join(r.iso_ranking.indistinguishable())})
        return pd.DataFrame(rows)

    def jmak_table(self) -> pd.DataFrame:
        """Avrami exponent m, B and mechanism class (cf. Table 5)."""
        return pd.DataFrame([{"T_iso_C": r.T_iso, "m": r.jmak.m, "m_se": r.jmak.m_se,
                              "B": r.jmak.B, "R2": r.jmak.r2, "mechanism": r.jmak.mechanism,
                              "in_Hancock_Sharp_band": r.jmak.in_band}
                             for r in self.runs if r.jmak is not None])

    def all_diagnostics(self) -> List[dg.Diagnostic]:
        out = list(self.diagnostics)
        for r in self.runs:
            out += [dg.Diagnostic(f"{d.check} [{r.name}]", d.level, d.message, d.value)
                    for d in r.diagnostics]
        return out

    def to_markdown(self) -> str:
        from .report import clc_markdown
        return clc_markdown(self)

    def save(self, outdir, plots: bool = True) -> None:
        from .report import save_clc
        save_clc(self, outdir, plots=plots)


def analyze_clc_run(run: TGARun, *, conversion: Optional[ConversionFn] = None,
                    T_iso: Optional[float] = None, cr_model: str = "F1",
                    cr_alpha_window=(0.05, 0.95), cr_mode: str = "stage",
                    iso_alpha_window=(0.05, 0.95), iso_mode: str = "remaining",
                    models: Sequence[str] = DEFAULT_MODELS, jmak_window=(0.15, 0.5),
                    min_prominence: float = 0.02, stage_bounds_C=None,
                    iso_t_window=None, jmak_t_origin: str = "onset") -> CLCRunResult:
    """Analyse one ramp-and-hold chemical-looping run.

    Stages are detected automatically from DTG peaks, or fixed with
    ``stage_bounds_C`` (e.g. ``[580]``).  ``cr_mode`` / ``iso_mode`` set how
    alpha is re-normalised inside non-isothermal / isothermal stages (see
    :func:`loopkin.conversion.renormalise`).

    ``iso_t_window`` restricts the isothermal-stage fits to a run-time window
    (min): a ``(t_start, t_end)`` tuple, a dict ``{T_iso: (t_start, t_end)}``
    (matched to the nearest hold temperature within 15 °C) or a callable
    ``f(run) -> (t_start, t_end)``.  ``jmak_t_origin`` sets the time origin of
    the JMAK plot: ``"onset"`` (isothermal onset, default) or ``"run"`` (t = 0 of
    the file, as in Güleç 2024).  The JMAK exponent depends strongly on this
    choice - see the validation notebooks.
    """
    conv = (conversion or _default_clc_conversion)(run)
    stages = detect_stages(run, conv, min_prominence=min_prominence, bounds_C=stage_bounds_C)
    T_iso = float(np.median(run.temperature[-max(5, len(run) // 20):])) if T_iso is None else T_iso
    diags: List[dg.Diagnostic] = []

    cr, crm = {}, {}
    for st in stages:
        if st.kind != "non-isothermal":
            continue
        try:
            sc = renormalise(conv, st.mask(len(conv.alpha)), cr_mode)
            cr[st.name] = coats_redfern(sc, cr_model, alpha_window=cr_alpha_window)
            crm[st.name] = coats_redfern_models(sc, models, alpha_window=cr_alpha_window)
        except ValueError as e:
            diags.append(dg.Diagnostic(f"Coats-Redfern {st.name}", "info", str(e)))
            continue
        diags.append(dg.low_activation_energy(cr[st.name].Ea_kJ, label=st.name))
        diags.append(dg.linearity(cr[st.name].fit.x, cr[st.name].fit.y,
                                  f"Coats-Redfern {cr_model}, {st.name}", "apparent Ea"))

    iso_conv = ranking = jm = None
    iso_stage = next((s for s in stages if s.kind == "isothermal"), None)
    t_iso = None
    if iso_stage is not None:
        t_iso = float(conv.time[iso_stage.start])
        mask = iso_stage.mask(len(conv.alpha))
        win = _resolve_window(iso_t_window, T_iso, run)
        if win is not None:     # an explicit window overrides the detected onset
            mask = (conv.time >= win[0]) & (conv.time <= win[1])
            if win[0] < t_iso:
                diags.append(dg.Diagnostic(
                    "Isothermal window", "info",
                    f"fit window starts at {win[0]:.2f} min, before the detected isothermal "
                    f"onset ({t_iso:.2f} min, {conv.temperature[iso_stage.start]:.0f} °C): "
                    "the first points are still non-isothermal"))
        try:
            if mask.sum() < 5:
                raise ValueError(f"fewer than 5 isothermal points in window {win}")
            iso_conv = renormalise(conv, mask, iso_mode)
            ranking = rank_models(iso_conv, models, iso_alpha_window, t_ref=t_iso)
            diags.append(dg.model_ambiguity(ranking.indistinguishable(), "isothermal stage"))
            b = ranking.best
            diags.append(dg.linearity(b.linear.x, b.linear.y,
                                      f"g(alpha) vs t, {b.model.code}, isothermal", "k"))
            if jmak_t_origin not in ("onset", "run"):
                raise ValueError("jmak_t_origin must be 'onset' or 'run'")
            jm = jmak(iso_conv, jmak_window,
                      t_ref=t_iso if jmak_t_origin == "onset" else float(run.time[0]))
        except ValueError as e:
            diags.append(dg.Diagnostic("Isothermal stage", "info", str(e)))
    else:
        diags.append(dg.Diagnostic("Isothermal stage", "info", "no isothermal hold detected"))
    if conversion is None:
        tail = max(3, len(conv.rate) // 50)
        diags.append(dg.final_conversion(float(np.median(conv.rate[-tail:])),
                                         float(np.max(conv.rate[stages[0].start:]))
                                         if stages else float(np.max(conv.rate)),
                                         run.metadata.get("mf_mg") is None))

    return CLCRunResult(run.name, T_iso, run, conv, stages, cr, crm, iso_conv, ranking, jm,
                        t_iso, diags)


def _resolve_window(win, T_iso, run):
    if win is None:
        return None
    if callable(win):
        return win(run)
    if isinstance(win, dict):
        if not win:
            return None
        key = min(win, key=lambda k: abs(float(k) - T_iso))
        return win[key] if abs(float(key) - T_iso) <= 15 else None
    return tuple(win)


def analyze_clc_series(runs: Sequence[TGARun], *, arrhenius_model: Optional[str] = None,
                       alphas=DEFAULT_ALPHAS, **kwargs) -> CLCSeriesResult:
    """Analyse chemical-looping runs held at different isothermal temperatures.

    ``arrhenius_model``: model whose k(T) feeds the Arrhenius fit of the
    isothermal stage (Güleç 2024 used ``"R3"``).  Default: the model with the
    lowest total dAIC over all runs.
    """
    results = [analyze_clc_run(r, **kwargs) for r in runs]
    results.sort(key=lambda r: r.T_iso)
    rankings = [r.iso_ranking for r in results if r.iso_ranking is not None]
    diags: List[dg.Diagnostic] = []
    arr, by_model, iso_df = None, pd.DataFrame(), None
    model = arrhenius_model
    if rankings:
        model = model or _consensus_model(rankings)
        rows = []
        for code in [f.model.code for f in rankings[0].fits]:
            Ts = [r.T_iso for r in results if r.iso_ranking is not None]
            ks = [next(f.k for f in r.iso_ranking.fits if f.model.code == code)
                  for r in results if r.iso_ranking is not None]
            if len(Ts) >= 2:
                a = arrhenius(Ts, ks)
                rows.append({"model": code, "Ea_kJ_mol": a.Ea_kJ, "Ea_ci_low": a.Ea_ci[0] / 1000,
                             "Ea_ci_high": a.Ea_ci[1] / 1000, "k0_per_min": a.A, "R2": a.r2})
                if code == model:
                    arr = a
        by_model = pd.DataFrame(rows)
        if arr is not None:
            diags.append(dg.arrhenius_curvature(arr.T_C, arr.k))
            diags.append(dg.low_activation_energy(arr.Ea_kJ, label="isothermal stage"))
            if len(by_model) > 1:
                spread = by_model["Ea_kJ_mol"].max() - by_model["Ea_kJ_mol"].min()
                diags.append(dg.Diagnostic(
                    "Model sensitivity of Ea", "info",
                    f"isothermal-stage Ea ranges {by_model['Ea_kJ_mol'].min():.0f}-"
                    f"{by_model['Ea_kJ_mol'].max():.0f} kJ/mol across models "
                    f"({spread:.0f} kJ/mol); isoconversional Ea is model-free", spread))
        isos = [(r.iso_conversion, r.t_iso) for r in results if r.iso_conversion is not None]
        if len(isos) >= 2:
            iso_df = isothermal_isoconversional([c for c, _ in isos], alphas,
                                                [t for _, t in isos])
            diags.append(dg.ea_dependence(iso_df))
    mechs = [r.jmak.mechanism for r in results if r.jmak is not None]
    if len(set(mechs)) > 1:
        changes = "; ".join(f"{r.T_iso:.0f} °C: {r.jmak.mechanism} (m = {r.jmak.m:.2f})"
                            for r in results if r.jmak is not None)
        diags.append(dg.Diagnostic("Mechanism change", "info",
                                   f"controlling mechanism changes with temperature - {changes}"))
    settings = {"arrhenius_model": model, **{k: v for k, v in kwargs.items()
                                              if not callable(v)}}
    return CLCSeriesResult(results, model or "", arr, by_model, iso_df, diags, settings)


# ===========================================================================
# generic isothermal series
# ===========================================================================
@dataclass
class IsothermalSeriesResult:
    temperatures: List[float]
    conversions: List[Conversion]
    t_refs: List[float]
    rankings: List[ModelRanking]
    model: str
    arrhenius: Optional[ArrheniusResult]
    arrhenius_by_model: pd.DataFrame
    jmak: List[JMAKResult]
    isoconversional: Optional[pd.DataFrame]
    diagnostics: List[dg.Diagnostic]

    def rate_table(self) -> pd.DataFrame:
        rows = []
        for T, r, j in zip(self.temperatures, self.rankings, self.jmak):
            f = next(x for x in r.fits if x.model.code == self.model)
            rows.append({"T_C": T, "model": self.model, "k_per_min": f.k, "k_se": f.k_se,
                         "R2": f.r2_linear, "best_model_AIC": r.best.model.code,
                         "equivalent_models": ", ".join(r.indistinguishable()),
                         "jmak_m": j.m, "mechanism": j.mechanism})
        return pd.DataFrame(rows)

    def to_markdown(self) -> str:
        from .report import isothermal_markdown
        return isothermal_markdown(self)


def analyze_isothermal(runs: Sequence[TGARun], *, conversion: Optional[ConversionFn] = None,
                       model: Optional[str] = None, models: Sequence[str] = DEFAULT_MODELS,
                       alpha_window=(0.05, 0.95), mode: str = "remaining",
                       jmak_window=(0.15, 0.5), alphas=DEFAULT_ALPHAS) -> IsothermalSeriesResult:
    """Model fitting + Arrhenius + JMAK + isoconversional for isothermal runs.

    Runs may include a heating ramp; analysis starts at the isothermal onset.
    """
    convs, trefs, temps, ranks, jms = [], [], [], [], []
    diags: List[dg.Diagnostic] = []
    for run in runs:
        conv = (conversion or mass_loss_conversion)(run)
        i0 = isothermal_onset(run)
        i0 = 0 if i0 is None else i0
        mask = np.zeros(len(conv.alpha), bool)
        mask[i0:] = True
        c = renormalise(conv, mask, mode) if conv.alpha[i0] > 1e-3 else conv.subset(mask)
        t0 = float(c.time[0])
        rk = rank_models(c, models, alpha_window, t_ref=t0)
        convs.append(c)
        trefs.append(t0)
        temps.append(float(np.median(c.temperature)))
        ranks.append(rk)
        jms.append(jmak(c, jmak_window, t_ref=t0))
        diags.append(dg.model_ambiguity(rk.indistinguishable(), f"{temps[-1]:.0f} °C"))
        diags.append(dg.linearity(rk.best.linear.x, rk.best.linear.y,
                                  f"{rk.best.model.code} at {temps[-1]:.0f} °C", "k"))
    model = model or _consensus_model(ranks)
    rows, arr = [], None
    if len(runs) >= 2:
        for code in [f.model.code for f in ranks[0].fits]:
            a = arrhenius(temps, [next(f.k for f in r.fits if f.model.code == code) for r in ranks])
            rows.append({"model": code, "Ea_kJ_mol": a.Ea_kJ, "Ea_ci_low": a.Ea_ci[0] / 1000,
                         "Ea_ci_high": a.Ea_ci[1] / 1000, "k0_per_min": a.A, "R2": a.r2})
            if code == model:
                arr = a
        diags.append(dg.arrhenius_curvature(arr.T_C, arr.k))
        diags.append(dg.low_activation_energy(arr.Ea_kJ))
    iso = None
    if len(runs) >= 2:
        iso = isothermal_isoconversional(convs, alphas, trefs)
        diags.append(dg.ea_dependence(iso))
    return IsothermalSeriesResult(temps, convs, trefs, ranks, model, arr, pd.DataFrame(rows),
                                  jms, iso, diags)


# ===========================================================================
# non-isothermal (multiple heating rates)
# ===========================================================================
@dataclass
class NonIsothermalResult:
    betas: List[float]
    conversions: List[Conversion]
    friedman: pd.DataFrame
    kas: pd.DataFrame
    ofw: pd.DataFrame
    coats_redfern: List[pd.DataFrame]
    diagnostics: List[dg.Diagnostic]

    def summary(self) -> pd.DataFrame:
        out = []
        for name, df in (("Friedman", self.friedman), ("KAS", self.kas), ("OFW", self.ofw)):
            e = df["Ea_kJ_mol"].dropna()
            out.append({"method": name, "Ea_mean_kJ_mol": e.mean(), "Ea_min": e.min(),
                        "Ea_max": e.max(), "variation": (e.max() - e.min()) / e.mean()})
        return pd.DataFrame(out)

    def to_markdown(self) -> str:
        from .report import nonisothermal_markdown
        return nonisothermal_markdown(self)


def analyze_nonisothermal(runs: Sequence[TGARun], *, betas: Optional[Sequence[float]] = None,
                          conversion: Optional[ConversionFn] = None, alphas=DEFAULT_ALPHAS,
                          models: Sequence[str] = DEFAULT_MODELS,
                          cr_alpha_window=(0.05, 0.95)) -> NonIsothermalResult:
    """Isoconversional (Friedman, KAS, OFW) + Coats-Redfern model screening."""
    convs = [(conversion or mass_loss_conversion)(r) for r in runs]
    if betas is None:
        betas = [r.metadata.get("heating_rate_K_min") for r in runs]
        if any(b is None for b in betas):
            from .nonisothermal import heating_rate
            betas = [heating_rate(c, c.window(0.05, 0.95)) for c in convs]
    fr = friedman(convs, alphas)
    ka = kas(convs, betas, alphas)
    of = ofw(convs, betas, alphas)
    crs = [coats_redfern_models(c, models, b, cr_alpha_window) for c, b in zip(convs, betas)]
    diags = [dg.ea_dependence(fr), dg.ea_dependence(ka), dg.ea_dependence(of)]
    e_fr, e_ka = fr["Ea_kJ_mol"].mean(), ka["Ea_kJ_mol"].mean()
    if np.isfinite(e_fr) and np.isfinite(e_ka) and abs(e_fr - e_ka) / e_ka > 0.15:
        diags.append(dg.Diagnostic(
            "Differential vs integral", "warning",
            f"Friedman ({e_fr:.0f}) and KAS ({e_ka:.0f} kJ/mol) disagree by >15 %: E varies "
            "with alpha or data are noisy; prefer Friedman / advanced integral methods"))
    diags.append(dg.low_activation_energy(e_fr, label="Friedman mean"))
    return NonIsothermalResult(list(betas), convs, fr, ka, of, crs, diags)


# ===========================================================================
# redox cycles
# ===========================================================================
@dataclass
class CyclesResult:
    run: TGARun
    steps: list
    performance: pd.DataFrame
    trends: List[CycleTrend]
    kinetics: pd.DataFrame
    diagnostics: List[dg.Diagnostic]

    def to_markdown(self) -> str:
        from .report import cycles_markdown
        return cycles_markdown(self)


def analyze_cycles(run: TGARun, *, theoretical_capacity: Optional[float] = None,
                   models: Sequence[str] = ("F1", "R2", "R3", "D3", "D4", "A2"),
                   alpha_window=(0.05, 0.9), fade_warn: float = 0.9, **split_kw) -> CyclesResult:
    """Split a multi-cycle run, compute per-cycle capacity/rates, fit a kinetic
    model to each step and check for capacity fade or mechanism change."""
    steps = split_redox(run, **split_kw)
    perf = cycle_performance(run, steps, theoretical_capacity=theoretical_capacity)
    trends, diags = [], []
    for kind in ("reduction", "oxidation"):
        if (perf["step"] == kind).sum() >= 2:
            for metric in ("R_OC", "max_rate_pct_min"):
                tr = cycle_trend(perf, metric, kind)
                trends.append(tr)
                if metric == "R_OC" and tr.retention < fade_warn:
                    diags.append(dg.Diagnostic(
                        f"Capacity fade ({kind})", "warning",
                        f"oxygen transport capacity retained {tr.retention:.0%} after "
                        f"{int(perf[perf.step == kind].cycle.max())} cycles", tr.retention))
    rows = []
    for st in steps:
        sub = run.slice(st.start, st.stop)
        try:
            conv = mass_loss_conversion(sub)
            rk = rank_models(conv, models, alpha_window)
        except ValueError:
            continue
        rows.append({"cycle": st.cycle, "step": st.kind, "best_model": rk.best.model.code,
                     "k_per_min": rk.best.k_alpha,
                     "equivalent_models": ", ".join(rk.indistinguishable())})
    kin = pd.DataFrame(rows)
    for kind in ("reduction", "oxidation"):
        d = kin[kin.step == kind] if len(kin) else kin
        if len(d) >= 2 and d.best_model.nunique() > 1:
            diags.append(dg.Diagnostic(f"Mechanism over cycles ({kind})", "info",
                                       "best-fitting model changes over cycles: " +
                                       ", ".join(f"c{c}:{m}" for c, m in
                                                 zip(d.cycle, d.best_model))))
    if not diags:
        diags.append(dg.Diagnostic("Cycle stability", "ok", "no capacity fade beyond threshold"))
    return CyclesResult(run, steps, perf, trends, kin, diags)


__all__ = ["analyze_clc_run", "analyze_clc_series", "analyze_isothermal",
           "analyze_nonisothermal", "analyze_cycles", "local_avrami_exponent"]
