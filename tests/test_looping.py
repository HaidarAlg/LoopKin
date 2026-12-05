"""Chemical-looping layer: stages, cycles, diagnostics, CLI."""

import numpy as np
import pytest

import loopkin as lk
from loopkin import diagnostics as dg
from loopkin.cli import main
from loopkin.segment import isothermal_onset, kinetic_start, temperature_segments
from loopkin.synthetic import clc_run, redox_cycles


@pytest.fixture(scope="module")
def clc_series():
    return [clc_run(T, noise=0.0005, seed=T) for T in (750, 800, 850, 900, 950)]


def test_temperature_segments(clc_series):
    r = clc_series[0]
    kinds = [s.kind for s in temperature_segments(r)]
    assert kinds == ["ramp", "isothermal", "ramp", "isothermal"]
    assert r.temperature[kinetic_start(r)] == pytest.approx(110, abs=2)
    assert r.temperature[isothermal_onset(r)] == pytest.approx(750, abs=5)


def test_three_stages_detected(clc_series):
    r = clc_series[0]
    conv = lk.fractional_reduction(r, m0=r.mass[kinetic_start(r)], mf=r.metadata["mf_mg"])
    st = lk.detect_stages(r, conv)
    assert [s.kind for s in st] == ["non-isothermal", "non-isothermal", "isothermal"]
    assert 450 < st[0].T_peak < 600                  # volatiles stage, cf. 450-580 °C
    assert 560 < st[1].T_range[0] < 640
    fixed = lk.detect_stages(r, conv, bounds_C=[580])
    assert fixed[1].T_range[0] == pytest.approx(580, abs=3)


def test_clc_pipeline_recovers_generating_parameters(clc_series):
    res = lk.analyze_clc_series(clc_series, arrhenius_model="R3")
    assert res.arrhenius.Ea_kJ == pytest.approx(234.28, rel=0.05)
    assert all(r.iso_ranking.best.model.code == "R3" for r in res.runs)
    s1 = res.nonisothermal_table().query("stage == 'Stage 1'")["Ea_kJ_mol"]
    assert s1.mean() == pytest.approx(119.82, rel=0.10)
    assert (res.jmak_table()["mechanism"] == "first-order / phase-boundary").all()
    md = res.to_markdown()
    assert "Diagnostics" in md and "Arrhenius" in md


def test_missing_mf_is_flagged():
    r = clc_run(750, hold_min=20)              # far from complete at 750 °C
    del r.metadata["mf_mg"]
    res = lk.analyze_clc_run(r)
    d = next(d for d in res.diagnostics if d.check == "Final mass Mf")
    assert d.level == "warning"


def test_redox_cycles_split_and_fade():
    run = redox_cycles(8, fade_per_cycle=0.03, noise=0.0005, seed=2)
    steps = lk.split_redox(run)
    assert sum(s.kind == "reduction" for s in steps) == 8
    assert sum(s.kind == "oxidation" for s in steps) == 8
    perf = lk.cycle_performance(run, steps)
    red = perf[perf.step == "reduction"]
    assert red["R_OC"].iloc[0] == pytest.approx(0.1006 * (1 - np.exp(-1.5 * 6)), rel=0.02)
    res = lk.analyze_cycles(run, theoretical_capacity=lk.OXYGEN_CAPACITY["CuO/Cu2O"])
    assert any(d.check.startswith("Capacity fade") for d in res.diagnostics)
    assert (res.kinetics.query("step == 'reduction'")["best_model"] == "F1").mean() >= 0.75


def test_redox_split_without_gas_column():
    run = redox_cycles(4, noise=0.0, seed=0)
    run.gas = None
    steps = lk.split_redox(run)
    assert [s.kind for s in steps] == ["reduction", "oxidation"] * 4


def test_diagnostics_units():
    assert dg.low_activation_energy(20.8).level == "warning"
    assert dg.low_activation_energy(120).level == "ok"
    assert dg.invariance({5: 1.0, 10: 0.8, 20: 0.6}, "sample mass").level == "warning"
    assert dg.invariance({5: 1.0, 10: 0.99}, "sample mass").level == "ok"
    # bending Arrhenius plot: chemical control at low T, diffusion at high T
    T = np.array([600, 650, 700, 750, 800, 850.0])
    k_chem = 1e12 * np.exp(-200e3 / (8.314 * (T + 273.15)))
    k_diff = 50 * ((T + 273.15) / 1000) ** 1.75
    k = 1 / (1 / k_chem + 1 / k_diff)
    assert dg.arrhenius_curvature(T, k).level == "warning"
    assert dg.arrhenius_curvature(T, k_chem).level == "ok"
    # external mass transfer: 5 mg/min of O2 uptake at 900 °C in a 10 mm pan (limit ~18)
    d = dg.external_mass_transfer(5.0, 900.0)
    assert d.level in ("warning", "fail")
    assert dg.external_mass_transfer(0.01, 900.0).level == "ok"
    x = np.linspace(0, 1, 50)
    assert dg.linearity(x, 2 * x + 1).level == "ok"
    assert dg.linearity(x, x ** 3).level == "warning"


def test_cli_demo_and_iso(tmp_path, capsys):
    assert main(["demo", "--out", str(tmp_path / "demo")]) == 0
    for name in ("report.md", "stages.png", "arrhenius.png", "isothermal_rate_constants.csv",
                 "diagnostics.csv"):
        assert (tmp_path / "demo" / name).exists(), name
    files = []
    from loopkin.synthetic import isothermal_run
    for T, k in ((700, 0.01), (750, 0.03), (800, 0.08)):
        f = tmp_path / f"iso_{T}.csv"
        isothermal_run("F1", k, T, 400, noise=0.001, seed=T).to_csv(f)
        files.append(str(f))
    assert main(["iso", *files]) == 0
    assert "Arrhenius" in capsys.readouterr().out


def test_resistance_split_recovers_series_resistances():
    from loopkin.synthetic import transfer_limited_run
    for kc, km, level in ((3.0, 0.5, "fail"), (1.0, 5.0, "ok"), (2.0, 2.0, "warning")):
        r = transfer_limited_run(kc, km, noise=0.0002, seed=1)
        s = dg.resistance_split(lk.fractional_reduction(r, m0=10, mf=9.4))
        assert s.k_chem == pytest.approx(kc, rel=0.12)
        assert s.k_mt == pytest.approx(km, rel=0.25)
        assert s.diagnostic.level == level


def test_stefan_tube_hu2016_conditions():
    """Hu et al. (2016) Applied Energy 161, 92: CLOU of a 60 % CuO carrier in
    Ar, 4.9 mm x 4 mm crucible, L = 3.5 mm.  P_eq 0.0048 bar (850 °C) to
    0.047 bar (950 °C).  10.4 mg released ~0.65 mg O2 in 280 s at 900 °C;
    the paper finds external transfer 'significant but not overwhelming'."""
    peq = lambda T: 0.0048 * np.exp(31336 * (1 / 1123.15 - 1 / (T + 273.15)))  # noqa: E731
    assert peq(950) == pytest.approx(0.047, rel=0.01)
    m_max = dg.max_external_rate(900, y_bulk=0.0, y_surface=peq(900), pan_diameter_mm=4.9,
                                 diffusion_length_mm=3.5)
    assert 0.2 < m_max < 0.6                       # mg/min, i.e. ~6 ug/s
    obs = 0.65 / (280 / 60)                        # mg/min
    d = dg.external_mass_transfer(obs, 900, y_bulk=0.0, y_surface=peq(900),
                                  pan_diameter_mm=4.9, diffusion_length_mm=3.5)
    assert d.level == "warning"
    assert dg.bulk_mole_fraction(55, 245) == pytest.approx(0.0648, abs=1e-3)
    # Stefan form reduces to the film model for dilute gas
    flux = -dg.stefan_tube_flux(900, 0.001, 0.0, 4.0)      # consumed gas: negative
    c = 101325 / (8.314462618 * 1173.15)
    assert flux == pytest.approx(c * dg.diffusivity(900) / 0.004 * 0.001, rel=2e-3)
