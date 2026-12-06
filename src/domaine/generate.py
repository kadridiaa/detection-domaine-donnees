"""Génération de jeux de données synthétiques réalistes, avec vérité terrain.

Chaque jeu correspond à un concept de l'ontologie. Les en-têtes de colonnes sont
volontairement « sales » (synonymes, abréviations, anglais, casse) pour que la
détection sémantique ne soit pas triviale, et des erreurs connues sont injectées
pour mesurer la détection d'erreurs.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from faker import Faker

TVA_RATES = [20.0, 20.0, 20.0, 10.0, 5.5, 2.1, 0.0]
LIBELLES = ["CB {}", "VIR SEPA {}", "PRLV {}", "RETRAIT DAB {}", "CHQ {}"]


@dataclass
class Dataset:
    concept: str
    df: pd.DataFrame
    mapping: dict[str, str]  # colonne -> clé de propriété (« concept.prop »), absente si bruit
    errors: set[tuple[int, str, str]] = field(default_factory=set)  # (ligne, colonne, type)


def _iban(rng: random.Random) -> str:
    return "FR" + f"{rng.randint(10, 99)}" + "".join(rng.choice("0123456789") for _ in range(23))


def _releve(n: int, rng: random.Random, np_rng: np.random.Generator, fake: Faker) -> pd.DataFrame:
    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(np.sort(np_rng.integers(0, 365, n)), unit="D")
    # Montants : beaucoup de petites dépenses, quelques gros virements (queue lourde).
    amounts = -np.round(np_rng.lognormal(3.5, 1.0, n), 2)
    credits = np_rng.random(n) < 0.15
    amounts[credits] = np.round(np_rng.lognormal(7.3, 0.4, credits.sum()), 2)
    solde = np.round(2500 + np.cumsum(amounts), 2)
    iban = _iban(rng)
    return pd.DataFrame({
        "date_operation": dates.strftime("%Y-%m-%d"),
        "libelle_operation": [rng.choice(LIBELLES).format(fake.company().upper()) for _ in range(n)],
        "montant_operation": amounts,
        "solde": solde,
        "iban": [iban] * n,
        "devise": ["EUR"] * n,
    })


def _facture(n: int, rng: random.Random, np_rng: np.random.Generator, fake: Faker) -> pd.DataFrame:
    ht = np.round(np_rng.lognormal(7.5, 1.0, n), 2)
    tva = np.array([rng.choice(TVA_RATES) for _ in range(n)])
    clients = [fake.company() for _ in range(max(5, n // 8))]
    sirets = {c: "".join(rng.choice("0123456789") for _ in range(14)) for c in clients}
    chosen = [rng.choice(clients) for _ in range(n)]
    dates = pd.to_datetime("2024-01-01") + pd.to_timedelta(np_rng.integers(0, 700, n), unit="D")
    return pd.DataFrame({
        "numero_facture": [f"FAC-{d.year}-{i + 1:05d}" for i, d in enumerate(dates)],
        "date_emission": dates.strftime("%Y-%m-%d"),
        "client": chosen,
        "siret_client": [sirets[c] for c in chosen],
        "montant_ht": ht,
        "taux_tva": tva,
        "montant_ttc": np.round(ht * (1 + tva / 100), 2),
    })


def _fiche_paie(n: int, rng: random.Random, np_rng: np.random.Generator, fake: Faker) -> pd.DataFrame:
    brut = np.round(np_rng.lognormal(8.0, 0.3, n), 2)
    brut = np.clip(brut, 1802, 25000)
    cotis = np.round(brut * np_rng.uniform(0.21, 0.24, n), 2)
    months = [f"2026-{rng.randint(1, 12):02d}" for _ in range(n)]
    return pd.DataFrame({
        "matricule": [f"EMP{rng.randint(0, 99999):05d}" for _ in range(n)],
        "periode": months,
        "salaire_brut": brut,
        "cotisations": cotis,
        "salaire_net": np.round(brut - cotis, 2),
        "heures": np.round(np_rng.choice([151.67, 151.67, 151.67, 120.0, 169.0], n), 2),
    })


GENERATORS = {"releve_compte": _releve, "facture": _facture, "fiche_paie": _fiche_paie}


def _messy_header(prop_name: str, synonyms: tuple[str, ...], rng: random.Random) -> str:
    """En-tête réaliste : nom technique, synonyme, abréviation ou variante de casse."""
    choice = rng.choice([prop_name, *synonyms, *synonyms])
    style = rng.choice(["raw", "upper", "snake", "title"])
    if style == "upper":
        return choice.upper()
    if style == "snake":
        return choice.lower().replace(" ", "_").replace("'", "")
    if style == "title":
        return choice.title()
    return choice


def _inject_errors(df: pd.DataFrame, concept: str, rate: float, rng: random.Random) -> set[tuple[int, str, str]]:
    """Injecte des erreurs connues. Les clés sont exprimées avec le nom de propriété."""
    errors: set[tuple[int, str, str]] = set()
    n = len(df)
    k = max(1, int(n * rate))
    numeric = [c for c in df.columns if pd.api.types.is_float_dtype(df[c]) and c not in ("taux_tva",)]
    for row in rng.sample(range(n), k):
        kind = rng.choice(["out_of_domain", "outlier", "pattern", "category", "rule", "type"])
        if kind == "out_of_domain" and numeric:
            col = rng.choice(numeric)
            df[col] = df[col].astype(object)
            df.at[row, col] = -abs(float(df.at[row, col])) * 1000 - 1e6
        elif kind == "outlier" and concept in ("facture", "fiche_paie"):
            col = "montant_ht" if concept == "facture" else "salaire_brut"
            df[col] = df[col].astype(object)
            df.at[row, col] = float(pd.to_numeric(df[col], errors="coerce").median()) * (60 if concept == "facture" else 5)
            # L'outlier casse aussi la règle TTC / net : on la compte dans la même ligne.
        elif kind == "pattern":
            col = {"releve_compte": "iban", "facture": "siret_client", "fiche_paie": "matricule"}[concept]
            df.at[row, col] = str(df.at[row, col])[:-3]
        elif kind == "category" and concept in ("releve_compte", "facture"):
            col = "devise" if concept == "releve_compte" else "taux_tva"
            df[col] = df[col].astype(object)
            df.at[row, col] = "EURO" if concept == "releve_compte" else 19.6
        elif kind == "rule" and concept in ("facture", "fiche_paie"):
            col = "montant_ttc" if concept == "facture" else "salaire_net"
            df[col] = df[col].astype(object)
            df.at[row, col] = round(float(df.at[row, col]) * 1.13, 2)
        elif kind == "type":
            col = rng.choice([c for c in df.columns if c.startswith(("date", "montant", "salaire"))] or list(df.columns))
            df[col] = df[col].astype(object)
            df.at[row, col] = rng.choice(["N/A", "#VALEUR!", "2025-13-45"])
        else:
            continue
        errors.add((row, col, kind))
    return errors


def generate_dataset(concept: str, ontology, n: int = 200, error_rate: float = 0.05,
                     seed: int = 0, noise_column: bool = True, generic_headers: float = 0.0) -> Dataset:
    """generic_headers : part des colonnes dont l'en-tête est anonyme (« col_3 »),
    pour lesquelles seul l'aspect numérique des valeurs peut aider."""
    rng, np_rng = random.Random(seed), np.random.default_rng(seed)
    fake = Faker("fr_FR")
    fake.seed_instance(seed)
    df = GENERATORS[concept](n, rng, np_rng, fake)
    errors = _inject_errors(df, concept, error_rate, rng)

    props = {p.name: p for p in ontology.properties_of(concept)}
    renames, used = {}, set()
    for k, col in enumerate(df.columns):
        if rng.random() < generic_headers:
            header = f"col_{k + 1}"
        else:
            header = _messy_header(col, props[col].synonyms, rng)
        while header in used:
            header += "_"
        used.add(header)
        renames[col] = header
    df = df.rename(columns=renames)
    mapping = {renames[c]: props[c].key for c in renames}
    errors = {(r, renames[c], k) for r, c, k in errors}

    if noise_column:
        df.insert(0, rng.choice(["id_ligne", "ID", "row"]), range(1, n + 1))
    # Ordre des colonnes mélangé, comme dans un export réel.
    cols = list(df.columns)
    rng.shuffle(cols)
    return Dataset(concept, df[cols], mapping, errors)


def generate_mixed(concepts: list[str], ontology, n: int = 200, seed: int = 0, **kw) -> Dataset:
    """Export fusionné de plusieurs domaines (colonnes juxtaposées), ex. relevé + facture."""
    parts = [generate_dataset(c, ontology, n=n, seed=seed + i, noise_column=False, **kw)
             for i, c in enumerate(concepts)]
    frames, mapping, errors = [], {}, set()
    for i, d in enumerate(parts):
        ren = {c: c if all(c not in p.df.columns for p in parts[:i]) else f"{c}_{i}" for c in d.df.columns}
        frames.append(d.df.rename(columns=ren))
        mapping.update({ren[c]: k for c, k in d.mapping.items()})
        errors.update((r, ren[c], kind) for r, c, kind in d.errors)
    return Dataset("+".join(concepts), pd.concat(frames, axis=1), mapping, errors)
