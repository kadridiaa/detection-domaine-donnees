"""Chargement de l'ontologie métier sous forme de graphe.

Le graphe a deux types de nœuds : les concepts (types de documents) et les
propriétés. Une arête concept -> propriété signifie « ce document contient ce champ ».
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import yaml


@dataclass(frozen=True)
class Property:
    concept: str
    name: str
    description: str
    type: str
    synonyms: tuple[str, ...] = ()
    min: float | str | None = None
    max: float | str | None = None
    pattern: str | None = None
    categories: tuple = ()
    distribution: str | None = None

    @property
    def key(self) -> str:
        """Identifiant unique dans le graphe : « concept.propriété »."""
        return f"{self.concept}.{self.name}"

    def text(self) -> str:
        """Texte complet de la propriété (pré-filtre lexical, export)."""
        return " ; ".join([self.name.replace("_", " "), *self.synonyms, self.description])

    def phrases(self) -> list[str]:
        """Formulations courtes comparées une à une à l'en-tête de colonne."""
        return [self.name.replace("_", " "), *self.synonyms]


@dataclass
class Ontology:
    graph: nx.DiGraph
    rules: dict[str, list[dict]] = field(default_factory=dict)

    @property
    def concepts(self) -> list[str]:
        return [n for n, d in self.graph.nodes(data=True) if d["kind"] == "concept"]

    @property
    def properties(self) -> list[Property]:
        return [d["prop"] for _, d in self.graph.nodes(data=True) if d["kind"] == "property"]

    def properties_of(self, concept: str) -> list[Property]:
        return [self.graph.nodes[k]["prop"] for k in self.graph.successors(concept)]

    def property(self, key: str) -> Property:
        return self.graph.nodes[key]["prop"]

    def label(self, concept: str) -> str:
        return self.graph.nodes[concept]["label"]

    def subgraph(self, concepts: list[str]) -> "Ontology":
        """Ontologie réduite aux concepts donnés et à leurs propriétés."""
        keep = set(concepts)
        for c in concepts:
            keep.update(self.graph.successors(c))
        return Ontology(self.graph.subgraph(keep).copy(), {c: r for c, r in self.rules.items() if c in concepts})


def load_ontology(path: str | Path) -> Ontology:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    g = nx.DiGraph()
    for cname, c in raw["concepts"].items():
        g.add_node(cname, kind="concept", label=c.get("label", cname), description=c.get("description", ""))
        for pname, p in c["properties"].items():
            prop = Property(
                concept=cname,
                name=pname,
                description=p.get("description", ""),
                type=p["type"],
                synonyms=tuple(p.get("synonyms", [])),
                min=p.get("min"),
                max=p.get("max"),
                pattern=p.get("pattern"),
                categories=tuple(p.get("categories", [])),
                distribution=p.get("distribution"),
            )
            g.add_node(prop.key, kind="property", prop=prop)
            g.add_edge(cname, prop.key)
    return Ontology(g, raw.get("rules", {}))
