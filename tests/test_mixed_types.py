import pandas as pd
import pytest

from domaine.profiling import mixed_type_columns


def test_flags_mostly_numeric_text_column():
    df = pd.DataFrame({
        "montant": ["12,5", "40", "7.25", "1 200", "quarante", "13", "8", "9", "10", "11"],
        "ville": ["Nice", "Paris", "Lyon", "Lille", "Nantes", "Nice", "Paris", "Lyon", "Lille", "Nantes"],
    })
    found = mixed_type_columns(df)
    assert set(found) == {"montant"}
    assert found["montant"]["part numérique"] == pytest.approx(0.9)
    assert found["montant"]["non numériques"] == 1
    assert found["montant"]["exemples"] == ("quarante",)


def test_ignores_clean_numeric_and_disguised_missing():
    df = pd.DataFrame({
        "age": [31, 40, 22, 57],
        "cp": ["06200", "75008", "N/A", "-"],
    })
    assert mixed_type_columns(df) == {}


def test_threshold_controls_detection():
    df = pd.DataFrame({"x": ["1", "2", "3", "a", "b"]})
    assert mixed_type_columns(df) == {}
    assert set(mixed_type_columns(df, min_share=0.5)) == {"x"}


def test_bad_threshold():
    with pytest.raises(ValueError):
        mixed_type_columns(pd.DataFrame({"x": ["1"]}), min_share=1)
