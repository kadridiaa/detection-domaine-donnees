import pandas as pd
import pytest

from domaine.profiling import disguised_missing


def test_finds_tokens_case_and_space_insensitive():
    df = pd.DataFrame({
        "cp": ["06200", "N/A", " n/a ", "-", "75008"],
        "ville": ["Nice", "Paris", "Lyon", "Lille", "Nantes"],
        "age": [31, None, 40, 22, 57],
    })
    found = disguised_missing(df)
    assert set(found) == {"cp"}
    assert found["cp"] == {"N/A": 1, "n/a": 1, "-": 1}


def test_min_count_filters_rare_forms():
    df = pd.DataFrame({"x": ["null", "null", "?", "a", "b"]})
    assert disguised_missing(df, min_count=2) == {"x": {"null": 2}}


def test_real_missing_values_are_not_counted():
    df = pd.DataFrame({"x": [None, float("nan"), "ok"]})
    assert disguised_missing(df) == {}


def test_custom_tokens_and_bad_argument():
    df = pd.DataFrame({"x": ["xx", "a"]})
    assert disguised_missing(df, tokens=frozenset({"xx"})) == {"x": {"xx": 1}}
    with pytest.raises(ValueError):
        disguised_missing(df, min_count=0)
