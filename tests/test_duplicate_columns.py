import pandas as pd

from domaine.profiling import duplicate_columns


def test_detecte_une_copie_meme_avec_casse_et_espaces():
    df = pd.DataFrame({
        "email": ["a@x.fr", "B@y.fr", None],
        "email_contact": [" A@x.fr", "b@y.fr", None],
        "ville": ["Nice", "Paris", "Lyon"],
    })
    assert duplicate_columns(df) == [("email", "email_contact")]


def test_aucune_paire_si_colonnes_differentes():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [1, 2, 4]})
    assert duplicate_columns(df) == []
