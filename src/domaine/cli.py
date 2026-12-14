"""Ligne de commande : `python -m domaine <commande>`."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer

from . import benchmark as bench
from .detection import detect
from .embeddings import get_embedder
from .generate import generate_dataset, generate_mixed
from .neo4j_export import to_cypher
from .ontology import load_ontology
from .rules import balance_breaks
from .validation import column_quality, summary, to_frame, validate

ROOT = Path(__file__).resolve().parents[2]
ONTO = ROOT / "ontologies" / "finance.yaml"
app = typer.Typer(add_completion=False, help="Détection de domaine et contrôle qualité de jeux de données.")


@app.command()
def generate(out: Path = ROOT / "data", seeds: int = 2, error_rate: float = 0.05):
    """Génère des jeux de démonstration (CSV + vérité terrain JSON)."""
    onto = load_ontology(ONTO)
    out.mkdir(parents=True, exist_ok=True)
    sets = [(f"{c}_{s}", generate_dataset(c, onto, seed=s, error_rate=error_rate))
            for c in onto.concepts for s in range(seeds)]
    sets.append(("mixte_releve_facture", generate_mixed(["releve_compte", "facture"], onto, seed=7)))
    for name, d in sets:
        d.df.to_csv(out / f"{name}.csv", index=False)
        truth = {"concept": d.concept, "mapping": d.mapping,
                 "errors": [{"row": r, "column": c, "kind": k} for r, c, k in sorted(d.errors)]}
        (out / f"{name}.truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8")
    typer.echo(f"{len(sets)} jeux écrits dans {out}")


@app.command(name="detect")
def detect_cmd(csv: Path, model: str = "tfidf", no_refine: bool = False, anomalies: int = 15,
               export: Path | None = None):
    """Détecte le domaine d'un CSV et liste les anomalies (--export : toutes les anomalies en CSV)."""
    onto = load_ontology(ONTO)
    df = pd.read_csv(csv, dtype=str, keep_default_na=False)
    det = detect(df, onto, get_embedder(model), refine=not no_refine)
    typer.echo(f"Domaines : {', '.join(onto.label(c) for c in det.concepts) or 'aucun'}")
    for col, (key, score) in det.mapping.items():
        typer.echo(f"  {col:<28} -> {key:<32} score {score:.2f}")
    if det.unmapped:
        typer.echo(f"  Hors domaine : {', '.join(det.unmapped)}")
    found = validate(df, onto, det)
    typer.echo(f"\n{len(found)} anomalies sur {len({a.row for a in found})} lignes")
    if found:
        typer.echo(summary(found).to_string())
        typer.echo("\nQualité par colonne (part des lignes)")
        typer.echo(column_quality(df, found).round(2).to_string())
    for a in found[:anomalies]:
        typer.echo(f"  ligne {a.row:<4} {a.column:<24} {a.kind:<14} {str(a.value)[:20]:<20} {a.detail}")
    cols = {key.split(".")[-1]: col for col, (key, _) in det.mapping.items()}
    if {"montant_operation", "solde"} <= cols.keys():
        breaks = balance_breaks(df[cols["montant_operation"]], df[cols["solde"]])
        typer.echo(f"Chaîne des soldes : {len(breaks)} rupture(s) {breaks[:10] or ''}")
    if export:
        to_frame(found).to_csv(export, index=False, encoding="utf-8")
        typer.echo(f"Anomalies exportées : {export}")


@app.command()
def benchmark(models: str = "tfidf,minilm", seeds: int = 5, out: Path = ROOT / "results"):
    """Compare modèles, score sémantique / combiné et raffinage de l'ontologie."""
    onto = load_ontology(ONTO)
    results = bench.run(onto, models.split(","), seeds=seeds)
    typer.echo(bench.save(results, out))


@app.command(name="export-neo4j")
def export_neo4j(out: Path = ROOT / "neo4j" / "ontologie.cypher"):
    """Écrit l'ontologie en script Cypher pour Neo4j."""
    out.write_text(to_cypher(load_ontology(ONTO)), encoding="utf-8")
    typer.echo(f"Script Cypher écrit : {out}")
