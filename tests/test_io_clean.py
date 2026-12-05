import numpy as np
import pytest

from loopkin import TGARun, read_tga
from loopkin.clean import (correct_buoyancy_linear, derivative, resample, smooth,
                           subtract_blank)
from loopkin.conversion import (OXYGEN_CAPACITY, carrier_conversion, combustion_efficiency,
                                fractional_oxidation, fractional_reduction, renormalise)


def test_read_plain_csv(tmp_path):
    f = tmp_path / "run.csv"
    f.write_text("Time (min),Temperature (°C),Weight (mg)\n0,30,10\n1,40,9.9\n2,50,9.7\n3,60,9.6\n",
                 encoding="utf-8")
    r = read_tga(f)
    assert r.mass_unit == "mg"
    np.testing.assert_allclose(r.time, [0, 1, 2, 3])
    np.testing.assert_allclose(r.mass[-1], 9.6)


def test_read_trios_like_with_preamble_seconds_kelvin(tmp_path):
    f = tmp_path / "trios.txt"
    f.write_text("Instrument\tTGA 5500\nSample\tCuO-coal\n\n"
                 "Time (s)\tTemperature (K)\tWeight (%)\n"
                 "0\t303.15\t100\n60\t313.15\t99.5\n120\t323.15\t98\n180\t333.15\t97\n",
                 encoding="utf-8")
    r = read_tga(f)
    np.testing.assert_allclose(r.time, [0, 1, 2, 3])
    np.testing.assert_allclose(r.temperature, [30, 40, 50, 60])
    assert r.mass_unit == "%"


def test_read_netzsch_like_semicolon_decimal_comma(tmp_path):
    f = tmp_path / "netzsch.csv"
    f.write_text("#FILE:test\n#SAMPLE:CuO\n##Temp./°C;Time/min;Mass/%\n"
                 "30,0;0,0;100,00\n40,0;1,0;99,50\n50,0;2,0;98,20\n60,0;3,0;97,00\n",
                 encoding="latin-1")
    r = read_tga(f)
    np.testing.assert_allclose(r.temperature, [30, 40, 50, 60])
    np.testing.assert_allclose(r.mass, [100, 99.5, 98.2, 97.0])
    np.testing.assert_allclose(r.time, [0, 1, 2, 3])


def test_read_with_gas_column(tmp_path):
    f = tmp_path / "gas.csv"
    f.write_text("time_min,temperature_C,mass_mg,gas\n0,900,10,N2\n1,900,10,fuel\n"
                 "2,900,9.5,fuel\n3,900,9.5,air\n", encoding="utf-8")
    r = read_tga(f)
    assert list(r.gas) == ["N2", "fuel", "fuel", "air"]


def test_explicit_columns_and_units(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("a,b,c\n0,30,0.010\n30,31,0.0099\n60,32,0.0098\n", encoding="utf-8")
    r = read_tga(f, time_col="a", temp_col="b", mass_col="c", time_unit="s", mass_unit="g")
    np.testing.assert_allclose(r.time, [0, 0.5, 1.0])
    np.testing.assert_allclose(r.mass, [10, 9.9, 9.8])


def test_roundtrip_csv(tmp_path):
    t = np.linspace(0, 10, 50)
    r = TGARun(t, 30 + 10 * t, 10 - 0.1 * t)
    r.to_csv(tmp_path / "r.csv")
    r2 = read_tga(tmp_path / "r.csv")
    np.testing.assert_allclose(r2.mass, r.mass)


def test_tgarun_validation_and_dedup():
    with pytest.raises(ValueError):
        TGARun([0, 1], [1, 2], [1, 2])
    r = TGARun([0, 1, 1, 2, 3], [0, 1, 1, 2, 3], [5, 4, 4, 3, 2])
    assert len(r) == 4                       # duplicate timestamp dropped


def test_blank_and_buoyancy():
    t = np.linspace(0, 10, 101)
    T = 30 + 50 * t
    true = 10 - 0.05 * t
    drift = 0.001 * (T - 30)
    run = TGARun(t, T, true + drift)
    blank = TGARun(t, T, 5 + drift)
    np.testing.assert_allclose(subtract_blank(run, blank).mass, true, atol=1e-12)
    np.testing.assert_allclose(correct_buoyancy_linear(run, 0.001).mass, true, atol=1e-12)


def test_smooth_and_derivative():
    x = np.linspace(0, 10, 501)
    y = np.sin(x)
    rng = np.random.default_rng(0)
    ys = smooth(y + rng.normal(0, 0.01, len(x)), 31)
    assert np.std(ys - y) < 0.005
    np.testing.assert_allclose(derivative(x, y)[5:-5], np.cos(x)[5:-5], atol=1e-3)
    # non-uniform grid
    xn = np.concatenate([np.linspace(0, 5, 1000, endpoint=False), np.linspace(5, 10, 50)])
    np.testing.assert_allclose(derivative(xn, np.sin(xn))[10:-3], np.cos(xn)[10:-3], atol=3e-2)


def test_resample_uniform():
    r = TGARun([0, 1, 3, 6], [0, 1, 3, 6], [10, 9, 7, 4])
    u = resample(r, dt_min=0.5)
    assert np.allclose(np.diff(u.time), 0.5)
    np.testing.assert_allclose(u.mass, 10 - u.time)


def test_conversions_match_paper_definitions():
    t = np.arange(5.0)
    run = TGARun(t, np.full(5, 900.0), [20.0, 19.0, 18.0, 17.0, 16.0])
    xr = fractional_reduction(run, m0=20.0, mf=16.0)
    np.testing.assert_allclose(xr.alpha, [0, 0.25, 0.5, 0.75, 1])
    ox = TGARun(t, np.full(5, 900.0), [16.0, 17.0, 18.0, 19.0, 20.0])
    np.testing.assert_allclose(fractional_oxidation(ox, mf=16, mox=20).alpha,
                               [0, 0.25, 0.5, 0.75, 1])
    assert combustion_efficiency(10.0, 0.4) == pytest.approx(96.0)


def test_carrier_conversion_cuo():
    R = OXYGEN_CAPACITY["CuO/Cu2O"]
    assert R == pytest.approx(0.1006, abs=2e-4)
    m = 10 * (1 - R * np.array([0, 0.5, 1.0]))
    run = TGARun([0, 1, 2], [900] * 3, m)
    np.testing.assert_allclose(carrier_conversion(run, 10, R).alpha, [0, 0.5, 1], atol=1e-12)
    np.testing.assert_allclose(carrier_conversion(run, 10, R, "oxidation").alpha, [1, 0.5, 0],
                               atol=1e-12)


def test_renormalise_modes():
    t = np.arange(6.0)
    run = TGARun(t, np.full(6, 800.0), [10, 9.8, 9.6, 9.0, 8.0, 7.0])
    c = fractional_reduction(run, m0=10, mf=5)
    mask = np.array([0, 0, 1, 1, 1, 1], bool)
    np.testing.assert_allclose(renormalise(c, mask, "stage").alpha, [0, 0.6 / 2.6, 1.6 / 2.6, 1])
    np.testing.assert_allclose(renormalise(c, mask, "remaining").alpha[-1], 2.6 / 4.6)
    np.testing.assert_allclose(renormalise(c, mask, "global").alpha, c.alpha[mask])
