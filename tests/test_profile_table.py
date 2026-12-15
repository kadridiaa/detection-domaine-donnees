import pandas as pd

from domaine.profiling import profile_table


def test_profile_table_types_and_missing():
    df = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "montant": ["10.5", "3.2", None, "7.0"],
        "date_operation": ["2026-01-02", "2026-01-03", "2026-01-04", ""],
    })
    t = profile_table(df).set_index("colonne")
    assert t.loc["id", "type"] == "int" and bool(t.loc["id", "index_technique"])
    assert t.loc["montant", "type"] == "float"
    assert t.loc["montant", "taux_manquant"] == 0.25
    assert t.loc["date_operation", "type"] == "date"
    assert t.loc["date_operation", "taux_manquant"] == 0.25


def test_profile_table_empty_frame():
    t = profile_table(pd.DataFrame({"a": []}))
    assert t.loc[0, "taux_manquant"] == 0.0
