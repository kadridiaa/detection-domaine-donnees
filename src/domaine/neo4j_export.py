"""Export de l'ontologie vers Neo4j (script Cypher idempotent).

Le graphe en mémoire (networkx) suffit à l'outil ; l'export permet d'explorer
l'ontologie dans Neo4j Browser et de l'interroger en Cypher (voir README).
"""

from __future__ import annotations

import json

from .ontology import Ontology


def _lit(v) -> str:
    return json.dumps(v, ensure_ascii=False)


def to_cypher(onto: Ontology) -> str:
    lines = ["// Généré par `domaine export-neo4j`. Rejouable : MERGE ne crée pas de doublons.",
             "CREATE CONSTRAINT concept_id IF NOT EXISTS FOR (c:Concept) REQUIRE c.id IS UNIQUE;",
             "CREATE CONSTRAINT property_id IF NOT EXISTS FOR (p:Propriete) REQUIRE p.id IS UNIQUE;"]
    for c in onto.concepts:
        lines.append(f"MERGE (c:Concept {{id: {_lit(c)}}}) SET c.label = {_lit(onto.label(c))};")
    for p in onto.properties:
        attrs = {"nom": p.name, "type": p.type, "description": p.description, "synonymes": list(p.synonyms)}
        for k in ("min", "max", "pattern", "distribution"):
            if getattr(p, k) is not None:
                attrs[k] = getattr(p, k)
        if p.categories:
            attrs["categories"] = [str(x) for x in p.categories]
        sets = ", ".join(f"p.{k} = {_lit(v)}" for k, v in attrs.items())
        lines.append(f"MERGE (p:Propriete {{id: {_lit(p.key)}}}) SET {sets};")
        lines.append(f"MATCH (c:Concept {{id: {_lit(p.concept)}}}), (p:Propriete {{id: {_lit(p.key)}}}) "
                     f"MERGE (c)-[:A_POUR_PROPRIETE]->(p);")
    for concept, rules in onto.rules.items():
        for r in rules:
            lines.append(f"MATCH (c:Concept {{id: {_lit(concept)}}}) MERGE (r:Regle {{id: {_lit(r['name'])}}}) "
                         f"SET r.expression = {_lit(r['expression'])} MERGE (c)-[:CONTRAINT_PAR]->(r);")
    return "\n".join(lines) + "\n"
