"""Contrôle de la qualité des valeurs une fois le domaine détecté.

Pour chaque colonne associée à une propriété, on vérifie :
- le type (valeur non convertible) ;
- le domaine de définition (min / max, motif, liste de catégories) ;
- la distribution (valeur aberrante selon un z-score robuste, médiane et MAD) ;
puis les règles entre propriétés du concept (ex. TTC = HT x (1 + TVA)).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

from . import rules
from .detection import Detection
from .ontology import Ontology, Property

ROBUST_Z = 6.0  # seuil volontairement strict : on préfère rater un cas limite que noyer l'analyste


@dataclass(frozen=True)
class Anomaly:
    row: int
    column: str
    kind: str  # type | out_of_domain | pattern | category | outlier | rule
    value: object
    detail: str


def to_frame(anomalies: list[Anomaly]) -> pd.DataFrame:
    """Anomalies sous forme de tableau (une ligne par anomalie), pour un export ou un filtrage."""
    return pd.DataFrame([vars(a) for a in anomalies], columns=[f.name for f in fields(Anomaly)])


def summary(anomalies: list[Anomaly]) -> pd.DataFrame:
    """Nombre d'anomalies par colonne et par type, colonnes les plus touchées en premier."""
    df = to_frame(anomalies)
    if df.empty:
        return pd.DataFrame(columns=["total"])
    out = df.pivot_table(index="column", columns="kind", values="row", aggfunc="count", fill_value=0)
    out.columns.name = None
    out["total"] = out.sum(axis=1)
    return out.sort_values("total", ascending=False)


def column_quality(df: pd.DataFrame, anomalies: list[Anomaly]) -> pd.DataFrame:
    """Par colonne : part de valeurs renseignées et part de lignes sans anomalie, pire colonne en premier.

    Une anomalie de règle porte sur plusieurs colonnes : elle est comptée pour chacune d'elles."""
    bad: dict[str, set] = {c: set() for c in df.columns}
    for a in anomalies:
        for c in ([a.column] if a.column in bad else a.column.split(",")):
            if c in bad:
                bad[c].add(a.row)
    n = len(df)
    filled = df.notna() & (df.astype(str).apply(lambda s: s.str.strip()) != "")
    out = pd.DataFrame({"renseigne": filled.mean(), "conforme": [1 - len(bad[c]) / n if n else np.nan for c in df.columns]},
                       index=df.columns)
    return out.sort_values("conforme", kind="stable")


def _as_number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _check_property(col: str, s: pd.Series, p: Property) -> list[Anomaly]:
    out: list[Anomaly] = []
    present = s.notna() & (s.astype(str).str.strip() != "")

    if p.type == "float" or (p.type == "category" and p.categories and isinstance(p.categories[0], float)):
        values = _as_number(s)
        bad_type = present & values.isna()
        out += [Anomaly(i, col, "type", s[i], "valeur non numérique") for i in s.index[bad_type]]
        if p.min is not None:
            for i in s.index[values < float(p.min)]:
                out.append(Anomaly(i, col, "out_of_domain", s[i], f"< min {p.min}"))
        if p.max is not None:
            for i in s.index[values > float(p.max)]:
                out.append(Anomaly(i, col, "out_of_domain", s[i], f"> max {p.max}"))
        if p.distribution in ("lognormal", "heavy_tailed"):
            out += _outliers(col, s, values, log=p.distribution == "lognormal", known=out)
    elif p.type == "date":
        dates = pd.to_datetime(s, errors="coerce", format="%Y-%m-%d")
        out += [Anomaly(i, col, "type", s[i], "date invalide") for i in s.index[present & dates.isna()]]
        if p.min:
            out += [Anomaly(i, col, "out_of_domain", s[i], f"avant {p.min}") for i in s.index[dates < p.min]]
        if p.max:
            out += [Anomaly(i, col, "out_of_domain", s[i], f"après {p.max}") for i in s.index[dates > p.max]]

    if p.pattern:
        rx = re.compile(p.pattern)
        for i in s.index[present]:
            if not rx.match(str(s[i]).strip()):
                out.append(Anomaly(i, col, "pattern", s[i], f"ne respecte pas {p.pattern}"))
    if p.categories:
        allowed = {str(c) for c in p.categories} | {str(float(c)) for c in p.categories if isinstance(c, (int, float))}
        for i in s.index[present]:
            v = str(s[i]).strip()
            if v not in allowed:
                try:
                    if str(float(v)) in allowed:
                        continue
                except ValueError:
                    pass
                out.append(Anomaly(i, col, "category", s[i], f"hors de {list(p.categories)}"))
    return out


def _outliers(col: str, s: pd.Series, values: pd.Series, log: bool, known: list[Anomaly]) -> list[Anomaly]:
    already = {a.row for a in known}
    v = values.abs() if not log else values.where(values > 0)
    v = np.log(v) if log else np.log1p(v)
    med = v.median()
    mad = (v - med).abs().median() * 1.4826
    if not mad or np.isnan(mad):
        return []
    z = (v - med) / mad
    return [Anomaly(i, col, "outlier", s[i], f"z robuste = {z[i]:.1f}")
            for i in s.index[z.abs() > ROBUST_Z] if i not in already]


def _check_rules(df: pd.DataFrame, onto: Ontology, det: Detection) -> list[Anomaly]:
    out: list[Anomaly] = []
    for concept in det.concepts:
        cols = {key.split(".")[1]: col for col, (key, _) in det.mapping.items() if key.startswith(concept + ".")}
        for rule in onto.rules.get(concept, []):
            ok = rules.evaluate(df, rule["expression"], cols)
            if ok is None:
                continue
            names = rules.rule_properties(rule["expression"], cols)
            bad = ok.eq(False)
            out += [Anomaly(i, ",".join(cols[n] for n in names), "rule", None, rule["name"]) for i in df.index[bad]]
    return out


def validate(df: pd.DataFrame, onto: Ontology, det: Detection) -> list[Anomaly]:
    anomalies: list[Anomaly] = []
    for col, (key, _) in det.mapping.items():
        anomalies += _check_property(col, df[col], onto.property(key))
    anomalies += _check_rules(df, onto, det)
    return sorted(anomalies, key=lambda a: (a.row, a.column))
