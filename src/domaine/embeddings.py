"""Modèles de représentation du texte, interchangeables pour le benchmark.

- TfidfEmbedder : n-grammes de caractères, rapide, sans téléchargement (référence).
- FastEmbedEmbedder : modèle Transformer multilingue (Sentence-Transformers) exporté
  en ONNX via fastembed, donc sans PyTorch à l'exécution.
"""

from __future__ import annotations

import unicodedata
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def normalize(text: str) -> str:
    """Minuscules, sans accents ni séparateurs techniques."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return text.lower().replace("_", " ").replace("°", " ")


class Embedder(Protocol):
    name: str

    def fit(self, corpus: list[str]) -> "Embedder": ...

    def encode(self, texts: list[str]) -> np.ndarray: ...


class TfidfEmbedder:
    name = "tfidf-char"

    def __init__(self) -> None:
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), preprocessor=normalize)

    def fit(self, corpus: list[str]) -> "TfidfEmbedder":
        self.vec.fit(corpus)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        m = self.vec.transform(texts).toarray()
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)


class FastEmbedEmbedder:
    def __init__(self, model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2") -> None:
        from fastembed import TextEmbedding  # import local : dépendance lourde, chargée à la demande

        self.name = model.split("/")[-1]
        self.model = TextEmbedding(model)

    def fit(self, corpus: list[str]) -> "FastEmbedEmbedder":
        return self  # modèle pré-entraîné : rien à ajuster

    def encode(self, texts: list[str]) -> np.ndarray:
        m = np.array(list(self.model.embed([normalize(t) for t in texts])))
        return m / np.linalg.norm(m, axis=1, keepdims=True)


def get_embedder(name: str) -> Embedder:
    if name == "tfidf":
        return TfidfEmbedder()
    if name == "minilm":
        return FastEmbedEmbedder()
    if name == "e5":
        return FastEmbedEmbedder("intfloat/multilingual-e5-large")
    raise ValueError(f"Modèle inconnu : {name} (tfidf, minilm, e5)")
