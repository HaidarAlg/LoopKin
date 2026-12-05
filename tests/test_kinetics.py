"""Recovery of known parameters from synthetic data."""

import numpy as np
import pytest

import loopkin as lk
from loopkin.conversion import mass_loss_conversion
from loopkin.isothermal import classify_avrami_exponent
from loopkin.stats import R_GAS
from loopkin.synthetic import Process, heating_rate_series, isothermal_run

EA, A = 150e3, 1e13  # J/mol, 1/min (non-isothermal series)
A_ISO = 2.3e6          # 1/min: k ~ 0.05/min at 750 °C (isothermal series)


def k_of(T, A=A_ISO):
    return A * np.exp(-EA / (R_GAS * (T + 273.15)))


# ------------------------------------------------------------------ isothermal
@pytest.mark.parametrize("code", ["F1", "R3", "D1", "D4", "A2", "A3", "P2"])
def test_isothermal_model_identified(code):
    run = isothermal_run(code, k=0.05, T_C=800, duration=80, noise=0.002, seed=1)
    conv = lk.fractional_reduction(run, m0=10.0, mf=5.0)   # known Mf (run not complete)
    rk = lk.rank_models(conv)
    assert code in rk.indistinguishable(delta_aic=10)
    fit = next(f for f in rk.fits if f.model.code == code)
    assert fit.k_alpha == pytest.approx(0.05, rel=0.03)


def test_arrhenius_recovers_parameters():
    T = np.array([700, 750, 800, 850, 900.0])
    rng = np.random.default_rng(3)
    k = k_of(T) * np.exp(rng.normal(0, 0.02, len(T)))
    res = lk.arrhenius(T, k)
    assert res.Ea_kJ == pytest.approx(150, rel=0.03)
    assert res.Ea_ci[0] < EA < res.Ea_ci[1]
    assert res.A_ci[0] < A_ISO < res.A_ci[1]


def test_isothermal_series_pipeline():
    runs = [isothermal_run("R3", k_of(T), T, duration=3 / k_of(T), noise=0.002, seed=int(T))
            for T in (700, 725, 750, 775)]
    res = lk.analyze_isothermal(runs)
    assert res.model in ("R3", "R2")
    assert res.arrhenius.Ea_kJ == pytest.approx(150, rel=0.03)
    iso = res.isoconversional["Ea_kJ_mol"]
    assert iso.mean() == pytest.approx(150, rel=0.03)
    assert all(d.level in ("ok", "info") for d in res.diagnostics if d.check == "Ea vs alpha")


@pytest.mark.parametrize("code,m_expected", [("F1", 1.0), ("R3", 1.07), ("D3", 0.54),
                                             ("D4", 0.57), ("A2", 2.0), ("A3", 3.0)])
def test_jmak_exponents_hancock_sharp(code, m_expected):
    run = isothermal_run(code, k=0.05, T_C=800, duration=80)
    j = lk.jmak(lk.fractional_reduction(run, m0=10.0, mf=5.0))
    assert j.m == pytest.approx(m_expected, abs=0.06)


def test_classify_avrami():
    assert classify_avrami_exponent(0.39)[0] == "diffusion-controlled"
    assert classify_avrami_exponent(0.58) == ("diffusion-controlled", True)
    assert classify_avrami_exponent(1.07) == ("first-order / phase-boundary", True)
    assert classify_avrami_exponent(1.55)[0] == "first-order / phase-boundary"
    assert classify_avrami_exponent(1.63)[0].startswith("nucleation")
    assert classify_avrami_exponent(2.63) == ("nucleation and growth (Avrami-Erofeev)", True)


def test_local_avrami_constant_for_single_model():
    run = isothermal_run("A2", k=0.05, T_C=800, duration=80)
    df = lk.local_avrami_exponent(lk.fractional_reduction(run, m0=10.0, mf=5.0),
                                  alpha_window=(0.1, 0.9))
    assert df["m_local"].median() == pytest.approx(2.0, abs=0.05)


# -------------------------------------------------------------- non-isothermal
@pytest.fixture(scope="module")
def single_step_runs():
    return heating_rate_series([Process("F1", A, EA)], [2, 5, 10, 20], T_start=100,
                               T_end=700, noise=0.0005, seed=0)


def test_isoconversional_single_step(single_step_runs):
    res = lk.analyze_nonisothermal(single_step_runs)
    for df in (res.friedman, res.kas, res.ofw):
        e = df["Ea_kJ_mol"].dropna()
        assert e.mean() == pytest.approx(150, rel=0.03), df.attrs["method"]
    assert res.diagnostics[0].level == "ok"         # Friedman: E constant


def test_coats_redfern_single_step(single_step_runs):
    conv = mass_loss_conversion(single_step_runs[2])
    cr = lk.coats_redfern(conv, "F1", beta=10)
    assert cr.Ea_kJ == pytest.approx(150, rel=0.03)
    assert np.log10(cr.A_per_min) == pytest.approx(13, abs=0.4)
    assert lk.coats_redfern(conv, "F1").beta == pytest.approx(10, rel=0.01)  # measured beta
    table = lk.coats_redfern_models(conv)
    assert table.iloc[0]["model"] in ("F1", "A2", "A3", "R3", "R2")


def test_multistep_detected():
    procs = [Process("F1", 1e10, 120e3, 0.5), Process("F1", 1e14, 220e3, 0.5)]
    runs = heating_rate_series(procs, [2, 5, 10, 20], T_start=200, T_end=1000, seed=0)
    res = lk.analyze_nonisothermal(runs)
    fr = next(d for d in res.diagnostics if d.check == "Ea vs alpha")
    assert fr.level == "fail"
    assert fr.value > 0.2


def test_isoconversional_needs_two_rates(single_step_runs):
    convs = [mass_loss_conversion(single_step_runs[0])] * 2
    with pytest.raises(ValueError):
        lk.kas(convs, [5, 5])
