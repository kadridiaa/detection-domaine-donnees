import pandas as pd
import pytest

from domaine.profiling import mixed_date_formats


def test_flags_column_with_two_formats():
    df = pd.DataFrame({
        "date_operation": ["05/03/2026", "06/03/2026", "2026-03-07", "08/03/2026", "09/03/2026"],
        "libelle": ["loyer", "courses", "salaire", "essence", "cinéma"],
    })
    found = mixed_date_formats(df)
    assert list(found) == ["date_operation"]
    assert list(found["date_operation"]) == ["JJ/MM/AAAA", "AAAA-MM-JJ"]
    assert found["date_operation"]["AAAA-MM-JJ"] == ("2026-03-07",)


def test_single_format_and_real_dates_are_ignored():
    df = pd.DataFrame({
        "d1": ["2026-01-01", "2026-01-02", None],
        "d2": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
        "n": [20260101, 20260102, 20260103],
    })
    assert mixed_date_formats(df) == {}


def test_free_text_with_a_few_dates_is_ignored():
    df = pd.DataFrame({"note": ["voir dossier", "2026-01-01", "05/03/2026", "rappeler", "ok"]})
    assert mixed_date_formats(df) == {}
    assert set(mixed_date_formats(df, min_share=0.4)) == {"note"}


def test_bad_threshold():
    with pytest.raises(ValueError):
        mixed_date_formats(pd.DataFrame({"x": ["1"]}), min_share=0)
