import pandas as pd
import pytest

from domaine.profiling import spelling_variants


def test_groups_case_and_space_variants():
    df = pd.DataFrame({
        "ville": ["Nice", "nice", "Nice ", "Paris", "Paris", "PARIS", "Lyon", "Nice"],
        "code": ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"],
    })
    found = spelling_variants(df)
    assert set(found) == {"ville"}
    groups = found["ville"]
    assert groups[0][0] == "Nice"            # groupe le plus fréquent en premier, forme dominante d'abord
    assert set(groups[0]) == {"Nice", "nice", "Nice "}
    assert set(groups[1]) == {"Paris", "PARIS"}


def test_clean_and_numeric_columns_are_ignored():
    df = pd.DataFrame({"ville": ["Nice", "Paris", "Nice"], "montant": [1.0, 2.0, 3.0]})
    assert spelling_variants(df) == {}


def test_internal_double_spaces_are_variants():
    df = pd.DataFrame({"statut": ["en cours", "en  cours", "terminé"]})
    assert set(spelling_variants(df)["statut"][0]) == {"en cours", "en  cours"}


def test_free_text_columns_are_skipped():
    df = pd.DataFrame({"note": [f"Remarque {i}" for i in range(10)] + ["remarque 1"]})
    assert spelling_variants(df, max_unique=5) == {}
    assert "note" in spelling_variants(df, max_unique=50)


def test_invalid_max_unique():
    with pytest.raises(ValueError):
        spelling_variants(pd.DataFrame({"a": ["x"]}), max_unique=1)
