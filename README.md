# Détection de domaine et qualité des données

Avant d'entraîner ou de déployer un modèle, il faut savoir **si la donnée convient à la tâche**. Cet outil prend un fichier CSV inconnu et répond à deux questions :

1. **De quel domaine métier relève chaque colonne ?** Par exemple, la colonne `base ht` est le *montant hors taxe* d'une *facture*.
2. **Quelles valeurs sortent de leur domaine ?** Un taux de TVA à 19,6 %, un IBAN tronqué, un TTC qui ne vaut pas HT × (1 + TVA), un salaire 5 fois au-dessus de la distribution.

Le **domaine** d'une colonne combine deux aspects, décrits dans une **ontologie métier** :

- **sémantique** : le sens de l'en-tête (« Total TTC », « gross amount », « net à payer ») ;
- **numérique** : le domaine de définition (type, bornes, motif, catégories) et la distribution attendue des valeurs.

![Application de démonstration](docs/demo.png)

## Fonctionnalités

- **Ontologie en graphe** (`ontologies/finance.yaml` chargée dans networkx). Elle couvre 3 concepts (relevé de compte, facture, bulletin de paie), 19 propriétés et des règles entre propriétés. Elle s'exporte vers **Neo4j** en Cypher.
- **Détection sémantique** des colonnes avec deux modèles interchangeables : TF-IDF sur n-grammes de caractères, et un Transformer multilingue (`paraphrase-multilingual-MiniLM-L12-v2`, exécuté en ONNX par fastembed).
- **Score combiné** : α × sémantique + (1 − α) × conformité des valeurs. Une colonne nommée `col_3` peut ainsi être reconnue par ses seules valeurs.
- **Sélection des domaines** : couverture gloutonne pondérée et affectation optimale (algorithme hongrois). Un export qui mélange un relevé et des factures donne bien deux domaines.
- **Raffinage de l'ontologie** : un pré-filtre lexical des concepts et un élagage par compatibilité de type. On fait 4 fois moins de comparaisons pour le même résultat.
- **Levée d'ambiguïté par les règles métier** : deux montants anonymes de même distribution (HT et TTC) sont départagés par la règle TTC = HT × (1 + TVA).
- **Contrôle qualité** : type, bornes, motif (IBAN, SIRET), catégories, valeurs aberrantes (z-score robuste sur médiane et MAD), règles entre colonnes.
- **Note de qualité par colonne** : part de valeurs renseignées et part de lignes sans anomalie, pire colonne en premier, pour savoir par où commencer le nettoyage.
- **Benchmark reproductible** sur des jeux générés avec erreurs injectées (vérité terrain connue).
- **Application de démonstration** Streamlit et **ligne de commande** Typer.

## Stack et choix

| Outil | Pourquoi |
|---|---|
| pandas, numpy | Profilage des colonnes et contrôles vectorisés. |
| scikit-learn (TF-IDF) | Référence rapide et sans téléchargement : les n-grammes de caractères résistent aux abréviations (`mnt`, `dt_op`). |
| fastembed + MiniLM multilingue | Embeddings Transformer en ONNX, sans PyTorch à l'exécution, en français comme en anglais. |
| networkx | L'ontologie est un graphe concept → propriété → règle ; on en extrait des sous-graphes pour le raffinage. |
| Neo4j (Cypher) | Explorer et interroger l'ontologie ; export idempotent (`MERGE`). |
| scipy | Algorithme hongrois (`linear_sum_assignment`) : une propriété par colonne, affectation globalement optimale. |
| Faker | Données synthétiques réalistes (entreprises, libellés) avec des erreurs connues. |
| Streamlit, Typer, pytest | Démo interactive, CLI, tests. |

## Architecture

```
ontologies/finance.yaml     Ontologie : concepts, propriétés (sens + domaine), règles
src/domaine/
  ontology.py               Chargement YAML -> graphe networkx, sous-graphes
  profiling.py              Profil de colonne : type dominant, exemples, index technique ; contrôles avant annotation (colonnes constantes, identifiants, manquants déguisés, colonnes numériques polluées par du texte, mêmes catégories écrites de plusieurs façons, dates écrites dans plusieurs formats, codes postaux qui ont perdu leur zéro initial, nombres à virgule décimale lus comme du texte, espaces et caractères invisibles qui cassent les jointures, valeurs saisies dans une autre unité ×100 / ×1000, textes coupés à une longueur fixe par un export, dates factices mises à la place d'une date inconnue : 1900-01-01, 1970-01-01, zéro d'Excel 1899-12-30, 9999-12-31), codes numériques mis pour « inconnu » hors de l'étendue des autres valeurs : -1, 999, 9999, -999
  embeddings.py             TF-IDF / Transformer derrière une même interface (benchmark)
  conformity.py             Aspect numérique : part des valeurs dans le domaine d'une propriété
  detection.py              Raffinage -> score combiné -> sélection des domaines -> règles
  rules.py                  Règles entre propriétés : levée d'ambiguïté et contrôle
  validation.py             Anomalies : type, bornes, motif, catégorie, outlier, règle
  generate.py               Jeux synthétiques à en-têtes « sales » + erreurs injectées
  benchmark.py              Comparaison modèles / score / raffinage, sortie Markdown
  neo4j_export.py           Ontologie -> script Cypher
  cli.py                    Commandes generate, detect, benchmark, export-neo4j
app.py                      Démo Streamlit
tests/                      11 tests pytest
```

```mermaid
flowchart LR
  CSV --> P[Profilage] --> R[Raffinage de l'ontologie]
  R --> S[Score sémantique<br/>embeddings] & N[Score numérique<br/>conformité]
  S & N --> C[Couverture gloutonne<br/>+ algorithme hongrois] --> G[Règles métier<br/>levée d'ambiguïté]
  G --> V[Contrôle qualité] --> A[Anomalies]
```

## Lancer le projet

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS : source .venv/bin/activate
pip install -e ".[app,dev]"

python -m domaine generate                                  # jeux d'exemple dans data/
python -m domaine detect data/mixte_releve_facture.csv      # domaines + anomalies
python -m domaine detect data/facture_0.csv --model minilm  # avec le Transformer
python -m domaine detect data/facture_0.csv --export anomalies.csv  # toutes les anomalies en CSV
python -m domaine benchmark --models tfidf,minilm           # results/benchmark.md
python -m domaine export-neo4j                              # neo4j/ontologie.cypher
streamlit run app.py                                        # démo
pytest
```

Neo4j (optionnel) : `docker compose -f neo4j/docker-compose.yml up`, puis ouvrir http://localhost:7474 (identifiants `neo4j` / `detection-domaine`) et lancer `:source /import/ontologie.cypher`. Exemple de requête :

```cypher
MATCH (c:Concept)-[:A_POUR_PROPRIETE]->(p:Propriete {type: "float"}) RETURN c.label, collect(p.nom)
```

## Résultats

Le benchmark porte sur 45 jeux générés (5 graines) de 200 lignes, avec 5 % d'erreurs injectées, dans trois scénarios :
- **simple** : en-têtes réalistes mais « sales » ;
- **anonymes** : 40 % des en-têtes remplacés par `col_k` ;
- **mixte** : deux domaines juxtaposés.

Tableau complet : [`results/benchmark.md`](results/benchmark.md). Extrait (TF-IDF) :

| Configuration | Scénario | Appariement | Rappel des erreurs | Comparaisons | Temps |
|---|---|---|---|---|---|
| Sémantique seul | anonymes | 61,0 % | 45,8 % | 120 | 379 ms |
| Combiné (α = 0,4) | anonymes | 100 % | 100 % | 120 | 391 ms |
| Combiné + raffinage | anonymes | 100 % | 100 % | 33 | 149 ms |
| Sémantique seul | mixte | 99,0 % (précision des erreurs 57,4 %) | 100 % | 241 | 737 ms |
| Combiné + raffinage | mixte | 100 % | 100 % | 96 | 351 ms |

Ce que montre le benchmark :

- **L'aspect numérique est indispensable** dès que les en-têtes sont pauvres : l'appariement passe de 61 % à 100 % sur les colonnes anonymes.
- **Le raffinage** fait 3,6 fois moins de comparaisons et va 2,6 fois plus vite, sans perte.
- **Les scores des modèles ne sont pas comparables tels quels.** MiniLM donne environ 0,6 de similarité entre deux textes courts sans rapport. Au départ, il ajoutait ainsi de faux domaines, et la précision des erreurs tombait à 4 %. La correction consiste à rapporter chaque score au bruit de fond de sa colonne (médiane). Après ce **contraste**, un même seuil (0,5) convient aux deux modèles. Ce réglage a été choisi sur des graines distinctes de celles du benchmark.
- **TF-IDF suffit sur cette ontologie**, car ses synonymes couvrent les en-têtes générés. Le Transformer devient utile pour des formulations absentes de l'ontologie.

**Limites** : les données sont synthétiques et générées à partir de la même ontologie que celle qui sert à la détection, donc les scores de 100 % sont optimistes. Sur des données réelles, il faudrait une vérité terrain annotée. Certaines ambiguïtés restent sans règle pour les lever (solde ↔ montant d'opération avec des en-têtes anonymes).

## Ce que j'ai appris

- **Embeddings de phrases** : un Transformer encode un texte en vecteur, et la similarité cosinus mesure la proximité de sens. Les scores bruts dépendent du modèle, d'où la normalisation (contraste par rapport à la médiane).
- **ONNX / fastembed** : exécuter un modèle Hugging Face exporté en ONNX, sans PyTorch, ce qui allège fortement le déploiement.
- **Ontologies et graphes** : modéliser un métier en concepts, propriétés et contraintes, puis l'explorer en Cypher (`MERGE` pour un import idempotent, contraintes d'unicité).
- **Affectation optimale** : l'algorithme hongrois résout « une colonne ↔ une propriété » globalement, là où un argmax par colonne peut affecter deux colonnes à la même propriété.
- **Statistiques robustes** : la médiane et la MAD résistent aux valeurs aberrantes qu'on cherche justement à détecter, contrairement à la moyenne et à l'écart-type.
- **Méthodologie d'évaluation** : séparer les données de calibration de celles de test, comparer contre une référence simple (TF-IDF), et diagnostiquer les erreurs avant de modifier l'algorithme.

## Pistes d'amélioration

- Annoter un vrai jeu (exports bancaires anonymisés, données ouvertes de marchés publics) pour mesurer la généralisation.
- Apprendre l'ontologie à partir des données : proposer de nouvelles propriétés pour les colonnes hors domaine (clustering des embeddings).
- Étendre les règles inter-lignes : la continuité des soldes d'un relevé est vérifiée (`rules.balance_breaks`), mais elle n'entre pas encore dans le score des anomalies.
- RAG sur la documentation métier pour enrichir automatiquement les synonymes de l'ontologie.
- Stocker l'ontologie directement dans Neo4j et y rattacher les résultats de détection.
