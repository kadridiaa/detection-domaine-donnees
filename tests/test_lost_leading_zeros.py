import pandas as pd
import pytest

from domaine.profiling import lost_leading_zeros


def test_flags_postal_codes_read_as_numbers():
    df = pd.DataFrame({
        "code_postal": [75008, 6200, 69001, 6000, 13001, 33000],
        "montant": [12.5, 40.0, 7.25, 1200.0, 13.0, 8.0],
        "ville": ["Paris", "Nice", "Lyon", "Nice", "Marseille", "Bordeaux"],
    })
    found = lost_leading_zeros(df)
    assert list(found) == ["code_postal"]
    assert found["code_postal"]["longueur attendue"] == 5
    assert found["code_postal"]["valeurs touchées"] == 2
    assert found["code_postal"]["exemples réparés"] == ("06200", "06000")


def test_ignores_quantities_and_clean_codes():
    df = pd.DataFrame({
        "age": [31, 40, 22, 57, 9],          # trop court pour être un code
        "cp_texte": ["06200", "75008", "69001", "06000", "13001"],
        "cp_ok": [75008, 69001, 13001, 33000, 59000],
        "solde": [-120, 4500, 3000, 2500, 1800],
    })
    assert lost_leading_zeros(df) == {}


def test_bad_threshold():
    with pytest.raises(ValueError):
        lost_leading_zeros(pd.DataFrame({"x": [1]}), min_share=0)
