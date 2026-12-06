"""Aspect numérique du domaine : à quel point les valeurs d'une colonne
respectent le domaine de définition d'une propriété (type, bornes, motif, catégories).

Le score est la part des valeurs conformes, entre 0 et 1. Il sert à la détection
(une colonne de 14 chiffres ressemble à un SIRET, pas à un montant) ; le contrôle
détaillé, valeur par valeur, est fait dans validation.py.
"""

from __future__ import annotations

import re

import pandas as pd

from .ontology import Property

FREE_TEXT_WEIGHT = 0.85


def conformity(s: pd.Series, p: Property, sample: int = 200) -> float:
    s = s.dropna().astype(str).str.strip()
    s = s[s != ""].head(sample)
    if s.empty:
        return 0.0
    ok = pd.Series(True, index=s.index)

    if p.type == "float":
        v = pd.to_numeric(s, errors="coerce")
        ok &= v.notna()
        if p.min is not None:
            ok &= ~(v < float(p.min))
        if p.max is not None:
            ok &= ~(v > float(p.max))
        # Un entier long (identifiant) n'est pas une mesure.
        ok &= s.str.len() < 12
    elif p.type == "date":
        ok &= pd.to_datetime(s, errors="coerce", format="%Y-%m-%d").notna()
    elif p.type == "text" and not p.pattern:
        # Texte libre : surtout des lettres, et des valeurs variées.
        ok &= s.str.contains(r"[A-Za-zÀ-ÿ]{3,}")

    if p.pattern:
        rx = re.compile(p.pattern)
        ok &= s.map(lambda x: bool(rx.match(x)))
    if p.categories:
        allowed = set()
        for c in p.categories:
            allowed.add(str(c))
            if isinstance(c, (int, float)):
                allowed.update({str(float(c)), str(int(c)) if float(c).is_integer() else str(c)})
        ok &= s.isin(allowed)
    score = float(ok.mean())
    # « Contient des lettres » est un indice faible : un motif précis doit l'emporter.
    return score * FREE_TEXT_WEIGHT if p.type == "text" and not p.pattern else score
