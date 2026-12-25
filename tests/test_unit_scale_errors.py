import pandas as pd
import pytest

from domaine.profiling import unit_scale_errors


def test_cents_and_grams_are_flagged_with_their_correction():
    prix = [12.5, 14.0, 9.9, 11.2, 13.4, 10.8, 12.0, 15.1, 1250.0, 11.9, 13.0, 12.2]
    poids = [2.1, 1.8, 2.4, 1950.0, 2.0, 2.2, 1.9, 2.3, 2.5, 1.7, 2.6, 2.0]
    r = unit_scale_errors(pd.DataFrame({"prix": prix, "poids_kg": poids}))
    assert r["prix"]["par facteur"] == {"×100": 1}
    assert r["prix"]["exemples"] == ((1250.0, 12.5),)
    assert r["poids_kg"]["par facteur"] == {"×1000": 1}
    assert r["poids_kg"]["exemples"][0] == (1950.0, 1.95)


def test_value_too_small_is_corrected_upwards_and_sign_is_kept():
    s = [-40.0, -35.5, -42.0, -38.0, -0.39, -41.0, -37.2, -39.9, -36.4, -43.1, -40.5]
    r = unit_scale_errors(pd.DataFrame({"solde": s}))["solde"]
    assert r["par facteur"] == {"÷100": 1}
    assert r["exemples"][0] == (-0.39, pytest.approx(-39.0))


def test_regular_outlier_without_plausible_factor_is_not_reported():
    s = [10.0, 11.0, 9.5, 10.5, 12.0, 9.8, 10.2, 11.5, 10.9, 47.0, 10.1]
    assert unit_scale_errors(pd.DataFrame({"x": s})) == {}


def test_short_text_and_boolean_columns_are_ignored():
    df = pd.DataFrame({"court": [1.0, 100.0, 1.0],
                       "txt": ["a", "b", "c"], "b": [True, False, True]})
    assert unit_scale_errors(df) == {}


def test_invalid_factor_raises():
    with pytest.raises(ValueError):
        unit_scale_errors(pd.DataFrame({"x": [1.0] * 12}), factors=(1,))
