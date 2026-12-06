"""Détection du domaine d'un jeu de données.

Le domaine d'une colonne combine deux aspects :
- sémantique : l'en-tête comparé aux formulations de chaque propriété (modèle d'embedding) ;
- numérique : la part des valeurs conformes au domaine de définition de la propriété.

Étapes :
1. Raffinage de l'ontologie (optionnel) : pré-filtre lexical des concepts plausibles, puis
   élagage des propriétés de type incompatible avec le profil de la colonne. Moins de
   comparaisons, donc plus rapide, pour un résultat équivalent (mesuré dans le benchmark).
2. Score colonne x propriété = alpha * sémantique + (1 - alpha) * numérique.
3. Sélection des domaines : couverture gloutonne pondérée. À chaque tour, on prend le
   concept qui explique le mieux les colonnes non couvertes et on lui affecte ses colonnes
   par affectation optimale (algorithme hongrois). Un jeu peut relever de plusieurs domaines.
4. Levée d'ambiguïté par les règles métier : si une règle (TTC = HT x (1 + TVA)) échoue sur la
   majorité des lignes, on permute les colonnes de même type pour la satisfaire.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .conformity import conformity
from .embeddings import Embedder, TfidfEmbedder, normalize
from .ontology import Ontology
from .profiling import COMPATIBLE, ColumnProfile, profile_frame
from .rules import resolve_with_rules


@dataclass
class Detection:
    concepts: list[str]
    mapping: dict[str, tuple[str, float]]  # colonne -> (clé de propriété, score)
    unmapped: list[str]
    comparisons: int
    seconds: float
    profiles: list[ColumnProfile] = field(default_factory=list)


def preselect_concepts(profiles: list[ColumnProfile], onto: Ontology, keep_ratio: float = 0.5) -> list[str]:
    """Pré-filtre lexical bon marché : score de chaque concept par n-grammes de caractères."""
    concepts = onto.concepts
    docs = [" ".join(p.text() for p in onto.properties_of(c)) for c in concepts]
    query = " ".join(p.name for p in profiles)
    emb = TfidfEmbedder().fit(docs + [query])
    scores = emb.encode(docs) @ emb.encode([query])[0]
    if scores.max() - np.median(scores) < 0.05:
        return concepts  # en-têtes sans signal (« col_1 »…) : rien à élaguer sans risque
    return [c for c, s in zip(concepts, scores) if s >= keep_ratio * scores.max()]


def semantic_scores(headers: list[str], props, embedder: Embedder) -> np.ndarray:
    """Similarité maximale entre chaque en-tête et les formulations de chaque propriété."""
    phrases, owner = [], []
    for j, p in enumerate(props):
        for ph in p.phrases():
            phrases.append(ph)
            owner.append(j)
    emb = embedder.fit(phrases + headers)
    sims = emb.encode([normalize(h) for h in headers]) @ emb.encode(phrases).T
    out = np.full((len(headers), len(props)), -1.0)
    for k, j in enumerate(owner):
        out[:, j] = np.maximum(out[:, j], sims[:, k])
    return contrast(out)


def contrast(sims: np.ndarray) -> np.ndarray:
    """Score relatif au bruit de fond de chaque colonne.

    Un Transformer donne ~0,6 de similarité entre deux textes courts quelconques, TF-IDF ~0.
    On rapporte donc chaque score à la médiane de sa ligne : (s - médiane) / (1 - médiane).
    Les seuils deviennent comparables d'un modèle à l'autre.
    """
    base = np.median(sims, axis=1, keepdims=True)
    return np.clip((sims - base) / np.clip(1 - base, 1e-6, None), 0, 1)


def detect(df: pd.DataFrame, onto: Ontology, embedder: Embedder, *, refine: bool = True,
           alpha: float = 0.4, threshold: float = 0.5) -> Detection:
    t0 = time.perf_counter()
    profiles = profile_frame(df)
    if refine:
        onto = onto.subgraph(preselect_concepts(profiles, onto))
    props = onto.properties

    if refine:
        allowed = np.array([[p.type in COMPATIBLE[c.dtype] for p in props] for c in profiles])
    else:
        allowed = np.ones((len(profiles), len(props)), dtype=bool)
    # Un index technique (1, 2, 3…) n'appartient à aucun domaine métier.
    allowed[[c.is_row_index for c in profiles]] = False

    sem = semantic_scores([c.name for c in profiles], props, embedder)
    num = np.zeros_like(sem)
    for i, c in enumerate(profiles):
        for j, p in enumerate(props):
            if allowed[i, j]:
                num[i, j] = conformity(df[c.name], p)
    scores = np.where(allowed, alpha * sem + (1 - alpha) * num, -1.0)

    mapping: dict[str, tuple[str, float]] = {}
    chosen: list[str] = []
    uncovered = set(range(len(profiles)))
    remaining = list(onto.concepts)
    while uncovered and remaining:
        best = None
        for concept in remaining:
            idx = [j for j, p in enumerate(props) if p.concept == concept]
            rows = sorted(uncovered)
            sub = scores[np.ix_(rows, idx)]
            r, c = linear_sum_assignment(-sub)
            pairs = [(rows[i], idx[j], sub[i, j]) for i, j in zip(r, c) if sub[i, j] >= threshold]
            gain = sum(s - threshold for *_, s in pairs)
            if pairs and (best is None or gain > best[0]):
                best = (gain, concept, pairs)
        if best is None:
            break
        _, concept, pairs = best
        chosen.append(concept)
        remaining.remove(concept)
        for i, j, s in pairs:
            mapping[profiles[i].name] = (props[j].key, round(float(s), 3))
            uncovered.discard(i)

    mapping = resolve_with_rules(df, onto, mapping, chosen)
    unmapped = [profiles[i].name for i in sorted(uncovered)]
    return Detection(chosen, mapping, unmapped, int(allowed.sum()), time.perf_counter() - t0, profiles)
