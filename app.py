"""Application de démonstration : `streamlit run app.py`."""

from pathlib import Path

import pandas as pd
import streamlit as st

from domaine.detection import detect
from domaine.embeddings import get_embedder
from domaine.generate import generate_dataset
from domaine.ontology import load_ontology
from domaine.validation import validate

ONTO = load_ontology(Path(__file__).parent / "ontologies" / "finance.yaml")

st.set_page_config(page_title="Détection de domaine", layout="wide")
st.title("Détection de domaine et qualité des données")
st.caption("Le domaine d'une colonne = son sens métier (en-tête) + son domaine de définition (valeurs).")

with st.sidebar:
    model = st.selectbox("Modèle sémantique", ["tfidf", "minilm"],
                         help="minilm : Transformer multilingue (téléchargé au premier usage)")
    alpha = st.slider("Poids de l'aspect sémantique", 0.0, 1.0, 0.4, 0.1)
    refine = st.checkbox("Raffiner l'ontologie (plus rapide)", value=True)
    st.divider()
    concept = st.selectbox("Jeu d'exemple", ONTO.concepts, format_func=ONTO.label)
    anon = st.slider("En-têtes anonymes", 0.0, 1.0, 0.0, 0.1)

upload = st.file_uploader("Déposer un CSV (sinon, un jeu d'exemple est généré)", type="csv")
if upload:
    df = pd.read_csv(upload, dtype=str, keep_default_na=False)
else:
    df = generate_dataset(concept, ONTO, seed=42, generic_headers=anon).df


@st.cache_resource
def embedder(name):
    return get_embedder(name)


det = detect(df, ONTO, embedder(model), refine=refine, alpha=alpha)
anomalies = validate(df, ONTO, det)

st.markdown("**Domaines détectés :** " + (" + ".join(ONTO.label(c) for c in det.concepts) or "aucun"))
c1, c2, c3 = st.columns(3)
c1.metric("Lignes en anomalie", f"{len({a.row for a in anomalies})} / {len(df)}")
c2.metric("Comparaisons", det.comparisons)
c3.metric("Temps", f"{det.seconds * 1000:.0f} ms")

st.subheader("Colonnes -> propriétés de l'ontologie")
st.dataframe(pd.DataFrame(
    [{"colonne": c, "propriété": k, "score": s} for c, (k, s) in det.mapping.items()]
    + [{"colonne": c, "propriété": "hors domaine", "score": None} for c in det.unmapped]),
    use_container_width=True)

st.subheader("Anomalies")
st.dataframe(pd.DataFrame([a.__dict__ for a in anomalies]).astype(str), use_container_width=True)

with st.expander("Données"):
    st.dataframe(df, use_container_width=True)
