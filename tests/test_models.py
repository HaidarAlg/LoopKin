import numpy as np
import pytest

from loopkin.models import DEFAULT_MODELS, MODELS, avrami_model, get_model

ALPHA = np.linspace(0.02, 0.97, 60)


@pytest.mark.parametrize("code", sorted(MODELS))
def test_inverse_roundtrip(code):
    m = get_model(code)
    np.testing.assert_allclose(m.g_inv(m.g(ALPHA)), ALPHA, atol=1e-8)


@pytest.mark.parametrize("code", sorted(MODELS))
def test_f_is_reciprocal_of_dg_dalpha(code):
    """g(alpha) = int d(alpha)/f(alpha)  =>  dg/d(alpha) = 1/f(alpha)."""
    m = get_model(code)
    a = np.linspace(0.05, 0.9, 40)
    h = 1e-6
    dg = (m.g(a + h) - m.g(a - h)) / (2 * h)
    np.testing.assert_allclose(dg * m.f(a), 1.0, rtol=1e-4)


def test_brief_models_present():
    for code in ("F1", "R3", "D1", "D3", "D4", "A2", "A3", "P2"):
        assert code in DEFAULT_MODELS


def test_known_values():
    assert get_model("F1").g(0.5) == pytest.approx(np.log(2))
    assert get_model("R3").g(0.875) == pytest.approx(0.5)
    assert get_model("D1").g(0.5) == pytest.approx(0.25)
    assert get_model("d4").code == "D4"          # case-insensitive lookup
    assert avrami_model(4).g(0.5) == pytest.approx(np.log(2) ** 0.25)


def test_unknown_model():
    with pytest.raises(KeyError):
        get_model("Z9")


def test_g_inv_saturates():
    assert get_model("R3").g_inv(5.0) == pytest.approx(1.0)
    assert get_model("D4").g_inv(1.0) == pytest.approx(1.0)
    assert get_model("F1").g_inv(-1.0) == pytest.approx(0.0)
