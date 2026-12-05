"""Validation on the data recovered from the figures of Güleç (2024).

Requires validation/data/gulec2024 (created by
validation/extract_gulec2024_figures.py); skipped otherwise.
"""

import numpy as np
import pandas as pd
import pytest

import loopkin as lk
from loopkin import diagnostics as dg
from loopkin.reference import gulec2024 as G

pytestmark = pytest.mark.skipif(not G.FIGURE_DATA_DIR.exists(),
                                reason="figure data not extracted")
HOT = G.TEMPERATURES_C[1:]          # 800-950 °C
EMULATE = dict(arrhenius_model="R3", iso_mode="global", iso_alpha_window=(0.0, 1.0),
               jmak_t_origin="run", jmak_window=(0.001, 0.999))


@pytest.mark.parametrize("phi", [0.5, 1.0, 2.0])
def test_fig5_points_reproduce_table4(phi):
    """R3 refit of the plotted points = Table 4 at 800-950 °C."""
    for i, T in enumerate(G.TEMPERATURES_C):
        d = G.figure_r3_points(phi, T)
        lf = lk.stats.linfit(d.time_min, d.g_R3)
        if T >= 800:
            assert lf.slope == pytest.approx(G.TABLE4_K[phi][i], rel=0.07)
            assert lf.r2 == pytest.approx(G.TABLE4_R2[phi][i], abs=0.02)
        else:   # finding: 750 °C table values come from a longer window
            assert lf.slope / G.TABLE4_K[phi][i] > 1.25


@pytest.mark.parametrize("phi", [0.5, 1.0, 2.0])
def test_fig4_points_reproduce_table3_stage2(phi):
    for T in G.TEMPERATURES_C:
        d = G.figure_coats_redfern_points(phi, 2, T)
        lf = lk.stats.linfit(d.inv_RT, d.y)
        Ea, _, r2 = G.TABLE3_STAGE2[phi][T]
        assert -lf.slope / 1000 == pytest.approx(Ea, abs=0.3)
        assert lf.r2 == pytest.approx(r2, abs=0.005)


def test_coats_redfern_plots_flagged_curved():
    flagged = [dg.linearity(d.inv_RT, d.y).level == "warning"
               for phi in (0.5, 1.0, 2.0) for st in (1, 2) for T in G.TEMPERATURES_C
               for d in [G.figure_coats_redfern_points(phi, st, T)]]
    assert sum(flagged) >= 25          # 28/30 at the time of writing


def test_fig1c_950_is_duplicate_of_fig1a():
    a = pd.read_csv(G.FIGURE_DATA_DIR / "fig1_runs" / "phi0.5_950C.csv").weight_pct.to_numpy()
    b = pd.read_csv(G.FIGURE_DATA_DIR / "fig1_runs" / "phi1.0_950C.csv").weight_pct.to_numpy()
    n = min(len(a), len(b)) - 5
    assert np.abs(a[5:n] - b[5:n]).max() < 0.01
    assert G.figure_run(1.0, 950).metadata["source"].startswith("weight rebuilt")


@pytest.mark.parametrize("phi", [0.5, 1.0, 2.0])
def test_pipeline_on_recovered_runs_reproduces_table4(phi):
    runs = G.figure_runs(phi)
    win = {T: G.figure_fit_window(phi, T) for T in G.TEMPERATURES_C}
    res = lk.analyze_clc_series(runs, iso_t_window=win, **EMULATE)
    k = res.isothermal_table().k_per_min.to_numpy()
    np.testing.assert_allclose(k[1:], G.TABLE4_K[phi][1:], rtol=0.08)
    ea = lk.arrhenius(HOT, k[1:]).Ea_kJ
    assert ea == pytest.approx(lk.arrhenius(HOT, G.TABLE4_K[phi][1:]).Ea_kJ, rel=0.03)
    mech = [lk.classify_avrami_exponent(m)[0] for m in res.jmak_table().m]
    paper = [lk.classify_avrami_exponent(m)[0] for m in G.TABLE5_M[phi]]
    assert sum(a == b for a, b in zip(mech, paper)) >= 4


def test_automatic_stages_on_recovered_runs():
    res = lk.analyze_clc_series(G.figure_runs(1.0))
    st = res.stage_table()
    s1 = st[st.stage == "Stage 1"]
    assert s1.T_at_max_rate_C.between(500, 580).all()     # paper: max ~560 °C, 450-580 °C
    onset = st[st.kind == "isothermal"]
    assert len(onset) == 5
    assert onset.T_start_C.sub(onset.T_iso_C).abs().max() < 10


def test_isothermal_onset_with_overshoot():
    """Real furnaces overshoot; the onset must still be found (750 °C run
    peaks at ~767 °C)."""
    r = G.figure_run(1.0, 750)
    i = lk.isothermal_onset(r)
    assert r.time[i] == pytest.approx(0.9, abs=0.15)
    assert r.temperature.max() > 760
