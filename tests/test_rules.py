"""Tests unitaires des règles inter-propriétés et de la normalisation des en-têtes."""

import math

import pandas as pd

from domaine.embeddings import normalize
from domaine.rules import evaluate, rule_properties, satisfaction

TTC = "abs(montant_ttc - montant_ht * (1 + taux_tva / 100)) <= 0.05"
COLS = {"montant_ht": "HT", "montant_ttc": "TTC", "taux_tva": "TVA"}


def _factures() -> pd.DataFrame:
    return pd.DataFrame({
        "HT": ["100", "200", "50", None],
        "TTC": ["120", "240", "70", "12"],   # 3e ligne fausse, 4e incomplète
        "TVA": ["20", "20", "20", "20"],
    })


def test_rule_properties_matches_whole_words_only():
    available = {"montant_ht": "a", "montant": "b", "taux_tva": "c"}
    assert rule_properties(TTC, available) == ["montant_ht", "taux_tva"]


def test_evaluate_flags_violations_and_keeps_missing_as_nan():
    ok = evaluate(_factures(), TTC, COLS)
    assert ok.iloc[0] and ok.iloc[1]
    assert not ok.iloc[2]
    assert math.isnan(ok.iloc[3])


def test_evaluate_not_applicable_when_rule_property_missing():
    assert evaluate(_factures(), TTC, {"montant_ht": "HT"}) is None
    assert evaluate(_factures(), "salaire_net < salaire_brut", COLS) is None


def test_satisfaction_ignores_incomplete_rows():
    assert satisfaction(_factures(), TTC, COLS) == 2 / 3


def test_satisfaction_none_when_no_complete_row():
    df = pd.DataFrame({"HT": [None, None], "TTC": ["1", "2"], "TVA": ["20", "20"]})
    assert satisfaction(df, TTC, COLS) is None


def test_normalize_headers():
    assert normalize("Montant_TTC") == "montant ttc"
    assert normalize("Numéro SIRET") == "numero siret"
    assert normalize("N° facture") == "n facture"
