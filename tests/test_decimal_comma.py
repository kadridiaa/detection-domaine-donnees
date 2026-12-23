import pandas as pd
import pytest

from domaine.profiling import decimal_comma_numbers


def test_flags_french_numbers_and_converts_examples():
    df = pd.DataFrame({"montant": ["12,5", "1 234,56", "7", "0,99"], "ville": ["Nice", "Lyon", "Paris", "Nantes"]})
    r = decimal_comma_numbers(df)
    assert list(r) == ["montant"]
    assert r["montant"]["part numérique"] == 1.0
    assert r["montant"]["valeurs à virgule"] == 3
    assert ("1 234,56", pytest.approx(1234.56)) in r["montant"]["exemples"]


def test_non_breaking_space_thousands():
    df = pd.DataFrame({"prix": ["1 000,5", "2,25"]})
    ex = dict(decimal_comma_numbers(df)["prix"]["exemples"])
    assert ex["1 000,5"] == pytest.approx(1000.5)


def test_ignores_numeric_columns_integers_only_and_text():
    df = pd.DataFrame({"x": [1.5, 2.5], "codes": ["12", "13"], "libelle": ["a,b", "c,d"]})
    assert decimal_comma_numbers(df) == {}


def test_threshold_and_validation():
    df = pd.DataFrame({"m": ["1,5", "abc", "def", "2,5"]})
    assert decimal_comma_numbers(df) == {}
    assert "m" in decimal_comma_numbers(df, min_share=0.5)
    with pytest.raises(ValueError):
        decimal_comma_numbers(df, min_share=0)
