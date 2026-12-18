import pandas as pd
import pytest

from domaine.profiling import candidate_keys


def test_identifiants_reconnus():
    df = pd.DataFrame({
        "num_client": ["C1", "C2", "C3", "C4"],
        "email": ["a@x.fr", "b@x.fr", "A@x.fr ", "d@x.fr"],  # doublon à la casse près
        "ville": ["Nice", "Nice", "Lyon", "Paris"],
        "contrat": ["K1", "K2", None, "K4"],
    })
    assert candidate_keys(df) == ["num_client"]
    assert candidate_keys(df, max_missing=0.25) == ["num_client", "contrat"]


def test_cellule_vide_compte_comme_manquante():
    df = pd.DataFrame({"ref": ["R1", "", "R3"]})
    assert candidate_keys(df) == []
    assert candidate_keys(df, max_missing=0.5) == ["ref"]


def test_cas_limites():
    assert candidate_keys(pd.DataFrame({"a": [1]})) == []
    with pytest.raises(ValueError):
        candidate_keys(pd.DataFrame({"a": [1, 2]}), max_missing=1)
