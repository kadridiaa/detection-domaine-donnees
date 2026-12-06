from pathlib import Path

import pandas as pd
import pytest

from domaine.conformity import conformity
from domaine.detection import detect
from domaine.embeddings import TfidfEmbedder
from domaine.generate import generate_dataset, generate_mixed
from domaine.neo4j_export import to_cypher
from domaine.ontology import load_ontology
from domaine.validation import validate

ONTO = load_ontology(Path(__file__).parents[1] / "ontologies" / "finance.yaml")


def test_ontology_graph():
    assert set(ONTO.concepts) == {"releve_compte", "facture", "fiche_paie"}
    assert ONTO.property("facture.montant_ht").type == "float"
    assert len(ONTO.subgraph(["facture"]).properties) == 7


def test_conformity_distinguishes_siret_from_amount():
    siret = pd.Series(["12345678901234", "98765432109876"])
    assert conformity(siret, ONTO.property("facture.siret_client")) == 1.0
    assert conformity(siret, ONTO.property("facture.montant_ht")) == 0.0


@pytest.mark.parametrize("concept", ["releve_compte", "facture", "fiche_paie"])
def test_detects_concept_and_maps_columns(concept):
    d = generate_dataset(concept, ONTO, seed=3)
    det = detect(d.df, ONTO, TfidfEmbedder())
    assert det.concepts == [concept]
    assert all(det.mapping[c][0] == k for c, k in d.mapping.items())
    # La colonne d'identifiant technique n'appartient à aucun domaine.
    assert len(det.unmapped) == 1


def test_mixed_export_yields_two_domains():
    d = generate_mixed(["releve_compte", "facture"], ONTO, seed=1)
    det = detect(d.df, ONTO, TfidfEmbedder())
    assert set(det.concepts) == {"releve_compte", "facture"}


def test_refinement_reduces_comparisons_without_changing_mapping():
    d = generate_dataset("facture", ONTO, seed=5)
    full = detect(d.df, ONTO, TfidfEmbedder(), refine=False)
    fast = detect(d.df, ONTO, TfidfEmbedder(), refine=True)
    assert fast.comparisons < full.comparisons
    assert {c: k for c, (k, _) in fast.mapping.items()} == {c: k for c, (k, _) in full.mapping.items()}


def test_injected_errors_are_found():
    d = generate_dataset("facture", ONTO, seed=2, error_rate=0.1)
    det = detect(d.df, ONTO, TfidfEmbedder())
    flagged = {a.row for a in validate(d.df, ONTO, det)}
    truth = {r for r, _, _ in d.errors}
    assert len(flagged & truth) / len(truth) >= 0.9
    assert len(flagged - truth) <= 1


def test_rule_ttc_detected_on_string_csv():
    df = pd.DataFrame({"Montant HT": ["100.00", "200.00"], "TVA %": ["20.0", "20.0"],
                       "Total TTC": ["120.00", "250.00"]})
    det = detect(df, ONTO, TfidfEmbedder())
    rules = [a for a in validate(df, ONTO, det) if a.kind == "rule"]
    assert [a.row for a in rules] == [1]


def test_rules_resolve_anonymous_ht_ttc_ambiguity():
    d = generate_dataset("facture", ONTO, seed=1000, generic_headers=1.0)
    det = detect(d.df, ONTO, TfidfEmbedder())
    for col, key in d.mapping.items():
        if key in ("facture.montant_ht", "facture.montant_ttc"):
            assert det.mapping[col][0] == key


def test_cypher_export_is_idempotent():
    cypher = to_cypher(ONTO)
    assert "MERGE (c:Concept {id: \"facture\"})" in cypher
    assert "CREATE (" not in cypher
