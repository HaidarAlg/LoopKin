"""Validation against the published tables of Güleç (2024), Fuel 378, 132911."""

import numpy as np
import pytest

import loopkin as lk
from loopkin.reference import gulec2024 as G


@pytest.mark.parametrize("phi", [0.5, 1.0, 2.0])
def test_table4_arrhenius_reproduced(phi):
    """Refitting the tabulated k(T) reproduces the published Ea, k0 and R2."""
    Ea, k0, r2 = G.TABLE4_ARRHENIUS[phi]
    res = lk.arrhenius(G.TEMPERATURES_C, G.TABLE4_K[phi])
    # k values are printed to two significant figures -> allow ~1 % in Ea
    assert res.Ea_kJ == pytest.approx(Ea, rel=0.01)
    assert res.A == pytest.approx(k0, rel=0.15)
    assert res.r2 == pytest.approx(r2, abs=0.002)


def test_table4_printed_typo_detected():
    """k(900 °C, phi = 1.0) printed as 3.3e-3 is inconsistent with the paper's
    own Ea/R2; 3.3e-1 reproduces them."""
    bad = lk.arrhenius(G.TEMPERATURES_C, G.TABLE4_K_AS_PRINTED_PHI1)
    good = lk.arrhenius(G.TEMPERATURES_C, G.TABLE4_K[1.0])
    assert bad.r2 < 0.5 and good.r2 > 0.99


@pytest.mark.parametrize("phi", [0.5, 1.0, 2.0])
def test_table5_mechanism_conclusions(phi):
    mech = [lk.classify_avrami_exponent(m)[0] for m in G.TABLE5_M[phi]]
    assert mech[-1].startswith("nucleation")                # 950 °C: Avrami-Erofeev
    if phi == 0.5:
        assert mech[0] == "diffusion-controlled"            # 750 °C, m = 0.39
    if phi == 1.0:
        assert mech[2] == mech[3] == "first-order / phase-boundary"   # 850-900 °C
    if phi == 2.0:
        assert mech[1] == mech[2] == mech[3] == "first-order / phase-boundary"


def test_stage2_low_ea_flagged_as_possible_mass_transfer():
    """Paper: at phi = 0.5 combustion is limited by O2 diffusion from CuO.
    The Stage-2 apparent Ea at phi = 0.5 (~21 kJ/mol) trips the low-Ea check."""
    from loopkin.diagnostics import low_activation_energy
    flags = [low_activation_energy(v[0]).level for v in G.TABLE3_STAGE2[0.5].values()]
    assert flags[:2] == ["warning", "warning"]
    assert all(low_activation_energy(v[0]).level == "ok" for v in G.TABLE3_STAGE2[2.0].values())
