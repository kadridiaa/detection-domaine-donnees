"""Règles entre propriétés d'un même concept (ex. TTC = HT x (1 + TVA)).

Utilisées deux fois : pour lever les ambiguïtés de la détection (deux montants
anonymes de même distribution) et pour signaler les lignes qui les violent.
"""

from __future__ import annotations

import itertools
import re

import pandas as pd

from .ontology import Ontology


def rule_properties(expression: str, available: dict[str, str]) -> list[str]:
    return [n for n in available if re.search(rf"\b{n}\b", expression)]


def evaluate(df: pd.DataFrame, expression: str, cols: dict[str, str]) -> pd.Series | None:
    """Série booléenne (True = règle respectée), NaN si une valeur manque. None si non applicable."""
    names = rule_properties(expression, cols)
    if not names:
        return None
    frame = pd.DataFrame({n: pd.to_numeric(df[cols[n]], errors="coerce") for n in names})
    try:
        ok = frame.eval(expression)
    except Exception:  # propriété de la règle absente du jeu : non applicable
        return None
    return ok.where(frame.notna().all(axis=1))


def balance_breaks(amount: pd.Series, balance: pd.Series, tol: float = 0.01) -> list:
    """Lignes où solde(t) != solde(t - 1) + montant(t), pour un relevé trié dans l'ordre des opérations.

    Une ligne dont une des trois valeurs manque n'est pas jugée. Un solde faux rompt la chaîne deux fois :
    sur sa ligne et sur la suivante ; un montant faux, une seule fois."""
    a, b = pd.to_numeric(amount, errors="coerce"), pd.to_numeric(balance, errors="coerce")
    gap = (b - b.shift() - a).abs()
    return list(gap.index[gap > tol + 1e-9])


def satisfaction(df: pd.DataFrame, expression: str, cols: dict[str, str]) -> float | None:
    ok = evaluate(df, expression, cols)
    if ok is None or ok.notna().sum() == 0:
        return None
    return float(ok.dropna().astype(bool).mean())


def resolve_with_rules(df: pd.DataFrame, onto: Ontology, mapping: dict[str, tuple[str, float]],
                       concepts: list[str], min_rate: float = 0.5) -> dict[str, tuple[str, float]]:
    """Permute les colonnes de même type quand une règle échoue sur la majorité des lignes."""
    mapping = dict(mapping)
    for concept in concepts:
        cols = {k.split(".")[1]: c for c, (k, _) in mapping.items() if k.startswith(concept + ".")}
        for rule in onto.rules.get(concept, []):
            expr = rule["expression"]
            rate = satisfaction(df, expr, cols)
            if rate is None or rate >= min_rate:
                continue
            names = rule_properties(expr, cols)
            by_type: dict[str, list[str]] = {}
            for n in names:
                by_type.setdefault(onto.property(f"{concept}.{n}").type, []).append(n)
            best, best_rate = cols, rate
            for group in by_type.values():
                for perm in itertools.permutations(group):
                    trial = dict(cols) | {n: cols[p] for n, p in zip(group, perm)}
                    r = satisfaction(df, expr, trial)
                    if r is not None and r > best_rate:
                        best, best_rate = trial, r
            if best is not cols:
                for name, col in best.items():
                    mapping[col] = (f"{concept}.{name}", mapping[col][1])
                cols = best
    return mapping
