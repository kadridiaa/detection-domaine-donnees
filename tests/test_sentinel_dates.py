import pandas as pd
import pytest

from domaine.profiling import sentinel_dates


def test_text_dates_with_placeholders_are_counted():
    df = pd.DataFrame({"naissance": ["12/05/1988", "01/01/1900", "01/01/1900", "23/11/1975", "30/12/1899"],
                       "fin_contrat": ["2027-06-30", "9999-12-31", "9999-12-31", "9999-12-31", "2026-01-15"]})
    out = sentinel_dates(df)
    assert out["naissance"] == {"date par défaut (1900-01-01)": 2, "zéro d'Excel (1899-12-30)": 1}
    assert out["fin_contrat"] == {"fin de validité (9999-12-31)": 3}


def test_datetime_column_and_unix_epoch():
    df = pd.DataFrame({"inscription": pd.to_datetime(["2024-03-01", "1970-01-01", "2025-07-14", "1970-01-01"])})
    assert sentinel_dates(df) == {"inscription": {"origine Unix (1970-01-01)": 2}}


def test_far_future_dates_and_time_part():
    df = pd.DataFrame({"livraison": ["2026-02-01 10:00", "2206-02-01 10:00", "2026-03-04 08:30"]})
    assert sentinel_dates(df) == {"livraison": {"après 2100": 1}}


def test_clean_columns_and_non_dates_are_not_flagged():
    df = pd.DataFrame({"date": ["05/03/2026", "2026-03-06", "07.03.2026"],
                       "ville": ["Nice", "Paris", "Lyon"],
                       "montant": [1900, 1970, 9999]})
    assert sentinel_dates(df) == {}


def test_mostly_text_column_is_skipped_unless_share_lowered():
    df = pd.DataFrame({"note": ["01/01/1900", "voir dossier", "inconnu", "à vérifier"]})
    assert sentinel_dates(df) == {}
    assert sentinel_dates(df, min_share=0.2) == {"note": {"date par défaut (1900-01-01)": 1}}


def test_invalid_month_is_not_a_date():
    df = pd.DataFrame({"code": ["13/45/2020", "99/99/9999", "01/01/1900"]})
    assert sentinel_dates(df, min_share=0.3) == {"code": {"date par défaut (1900-01-01)": 1}}


def test_bad_share_raises():
    with pytest.raises(ValueError):
        sentinel_dates(pd.DataFrame({"a": ["x"]}), min_share=0)
