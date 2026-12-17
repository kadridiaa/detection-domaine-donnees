import pandas as pd
import pytest

from domaine.profiling import constant_columns


def test_colonne_constante_et_colonne_vide():
    df = pd.DataFrame({
        "pays": ["FR", "FR ", "FR", None],
        "vide": [None, None, None, None],
        "ville": ["Nice", "Paris", "Lyon", "Nice"],
    })
    assert constant_columns(df) == {"pays": "FR", "vide": None}


def test_seuil_quasi_constant():
    df = pd.DataFrame({"statut": ["actif"] * 9 + ["inactif"], "id": range(10)})
    assert constant_columns(df) == {}
    assert constant_columns(df, min_share=0.9) == {"statut": "actif"}


def test_seuil_invalide():
    with pytest.raises(ValueError):
        constant_columns(pd.DataFrame({"a": [1]}), min_share=0)
