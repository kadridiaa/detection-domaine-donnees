import pandas as pd
import pytest

from domaine.profiling import sentinel_numbers


def test_codes_outside_the_range_are_flagged():
    df = pd.DataFrame({"age": [34, 51, 999, 27, 999, 62, 999, 45],
                       "solde": [120.5, -1, 80.0, -1, 340.2, -1, 15.0, 60.0]})
    out = sentinel_numbers(df)
    assert out["age"] == {999: 3}
    assert out["solde"] == {-1: 3}


def test_values_inside_the_range_are_kept():
    # 99 € est un prix plausible ici : il y a des prix au-dessus
    df = pd.DataFrame({"prix": [99, 99, 99, 150, 20, 310, 45, 99],
                       "variation": [-1, -3, 2, -1, 5, -1, 0, 4]})
    assert sentinel_numbers(df) == {}


def test_text_column_with_numbers_and_min_count():
    df = pd.DataFrame({"code": ["12", "9999", "7", "9999", "15", "3"],
                       "ville": ["Nice", "Lyon", "Paris", "Nice", "Lyon", "Paris"]})
    assert sentinel_numbers(df, min_count=2) == {"code": {9999: 2}}
    assert sentinel_numbers(df) == {}


def test_invalid_min_count():
    with pytest.raises(ValueError):
        sentinel_numbers(pd.DataFrame({"a": [1]}), min_count=0)
