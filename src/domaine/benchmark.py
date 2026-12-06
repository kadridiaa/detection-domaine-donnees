"""Benchmark : comparer modèles, poids sémantique/numérique et raffinage de l'ontologie.

Scénarios (vérité terrain connue, jeux générés) :
- simple   : en-têtes réalistes mais « sales » (synonymes, anglais, casse) ;
- anonymes : 40 % des en-têtes remplacés par « col_k » ;
- mixte    : deux domaines juxtaposés dans le même export.

Métriques :
- précision de l'appariement colonne -> propriété ;
- domaines exacts : l'ensemble des concepts détectés est exactement le bon ;
- précision et rappel de la détection d'erreurs, au niveau des lignes ;
- temps moyen et nombre de comparaisons colonne x propriété.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import pandas as pd

from .detection import detect
from .embeddings import get_embedder
from .generate import generate_dataset, generate_mixed
from .ontology import Ontology
from .validation import validate


def scenarios(onto: Ontology, seeds: int):
    for seed in range(seeds):
        for c in onto.concepts:
            yield "simple", generate_dataset(c, onto, seed=seed)
            yield "anonymes", generate_dataset(c, onto, seed=1000 + seed, generic_headers=0.4)
        for pair in itertools.combinations(onto.concepts, 2):
            yield "mixte", generate_mixed(list(pair), onto, seed=2000 + seed)


def run(onto: Ontology, models: list[str], seeds: int = 5) -> pd.DataFrame:
    data = list(scenarios(onto, seeds))
    rows = []
    for model in models:
        embedder = get_embedder(model)
        for alpha, refine in [(1.0, False), (0.4, False), (0.4, True)]:
            for scen, d in data:
                det = detect(d.df, onto, embedder, refine=refine, alpha=alpha)
                correct = sum(det.mapping.get(c, (None,))[0] == k for c, k in d.mapping.items())
                flagged = {a.row for a in validate(d.df, onto, det)}
                truth = {r for r, _, _ in d.errors}
                rows.append({
                    "modèle": embedder.name, "alpha": alpha, "raffinage": refine, "scénario": scen,
                    "appariement": correct / len(d.mapping),
                    "domaines_exacts": float(set(det.concepts) == set(d.concept.split("+"))),
                    "tp": len(flagged & truth), "fp": len(flagged - truth), "fn": len(truth - flagged),
                    "secondes": det.seconds, "comparaisons": det.comparisons,
                })
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    keys = ["modèle", "alpha", "raffinage", "scénario"]
    g = results.groupby(keys)
    out = g[["appariement", "domaines_exacts", "secondes", "comparaisons"]].mean()
    sums = g[["tp", "fp", "fn"]].sum()
    out["précision_erreurs"] = sums.tp / (sums.tp + sums.fp)
    out["rappel_erreurs"] = sums.tp / (sums.tp + sums.fn)
    return out.reset_index()


def to_markdown(summary: pd.DataFrame) -> str:
    s = summary.copy()
    for c in ["appariement", "domaines_exacts", "précision_erreurs", "rappel_erreurs"]:
        s[c] = (s[c] * 100).map("{:.1f} %".format)
    s["secondes"] = (s["secondes"] * 1000).map("{:.0f} ms".format)
    s["comparaisons"] = s["comparaisons"].map("{:.0f}".format)
    s["alpha"] = s["alpha"].map(lambda a: "sémantique seul" if a == 1.0 else f"combiné ({a})")
    s = s.rename(columns={"alpha": "score", "secondes": "temps"})
    header = "| " + " | ".join(s.columns) + " |\n|" + "---|" * len(s.columns) + "\n"
    return header + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in s.itertuples(index=False))


def save(results: pd.DataFrame, out_dir: Path) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "benchmark_brut.csv", index=False)
    md = to_markdown(summarize(results))
    (out_dir / "benchmark.md").write_text(md + "\n", encoding="utf-8")
    return md
