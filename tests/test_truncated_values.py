import random

import pandas as pd

from domaine.profiling import truncated_values

STREETS = ["Rue de la République", "Avenue Jean Médecin", "Boulevard Gambetta", "Rue Saint-François-de-Paule",
           "Promenade des Anglais", "Avenue de la Californie", "Rue Pastorelli", "Boulevard du Mont-Boron"]


def _addresses(n=300, seed=0):
    rng = random.Random(seed)
    return [f"{rng.randint(1, 250)} {rng.choice(STREETS)}, appartement {rng.randint(1, 60)}, 06000 Nice"
            for _ in range(n)]


def test_addresses_cut_at_thirty_characters_are_flagged():
    full = _addresses()
    cut = [a[:30] for a in full]
    out = truncated_values(pd.DataFrame({"adresse": cut}))
    assert out["adresse"]["longueur max"] == 30
    assert out["adresse"]["part"] > 0.5
    assert all(len(e) == 30 for e in out["adresse"]["exemples"])


def test_untruncated_free_text_is_not_flagged():
    assert truncated_values(pd.DataFrame({"adresse": _addresses()})) == {}


def test_fixed_length_codes_are_not_flagged():
    df = pd.DataFrame({"iban": [f"FR76{i:023d}" for i in range(200)]})
    assert truncated_values(df) == {}


def test_short_columns_and_numbers_are_ignored():
    df = pd.DataFrame({"ville": ["Nice", "Cannes", "Antibes"] * 20, "montant": range(60)})
    assert truncated_values(df) == {}


def test_partial_truncation_is_detected():
    rng = random.Random(1)
    short = [f"{rng.randint(1, 99)} Rue Pastorelli, Nice" for _ in range(200)]   # moins de 40 caractères
    cut = [a[:40] for a in _addresses(100, seed=1)]                               # coupées à 40
    out = truncated_values(pd.DataFrame({"adresse": short + cut}))
    assert out["adresse"]["longueur max"] == 40
    assert out["adresse"]["valeurs à la limite"] == 100
