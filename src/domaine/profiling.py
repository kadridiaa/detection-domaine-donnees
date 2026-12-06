"""Profil d'une colonne : type dominant et résumé textuel des valeurs.

Le profil sert deux fois : il enrichit le texte embeddé (en-tête + exemples de
valeurs) et il permet d'élaguer les propriétés de type incompatible (raffinage).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

# Types de l'ontologie compatibles avec chaque type observé.
COMPATIBLE = {
    "float": {"float", "category"},
    "int": {"float", "category", "text"},
    "date": {"date"},
    "text": {"text", "category"},
}


@dataclass(frozen=True)
class ColumnProfile:
    name: str
    dtype: str  # float | int | date | text
    n_unique: int
    examples: tuple[str, ...]
    is_row_index: bool = False  # entiers consécutifs : numéro de ligne technique

    def text(self) -> str:
        return f"{self.name.replace('_', ' ')} ; {' ; '.join(self.examples)}"


def _share(mask: pd.Series) -> float:
    return float(mask.mean()) if len(mask) else 0.0


def profile_column(name: str, s: pd.Series, n_examples: int = 3) -> ColumnProfile:
    s = s.dropna().astype(str).str.strip()
    nums = pd.to_numeric(s, errors="coerce")
    dates = pd.to_datetime(s, errors="coerce", format="%Y-%m-%d")
    # Le type dominant tolère quelques valeurs invalides : ce sont justement les erreurs à détecter.
    if _share(dates.notna()) >= 0.8:
        dtype = "date"
    elif _share(nums.notna()) >= 0.8:
        dtype = "int" if (nums.dropna() % 1 == 0).all() and not s.str.contains(r"\.").any() else "float"
    else:
        dtype = "text"
    examples = tuple(s.drop_duplicates().head(n_examples))
    is_index = dtype == "int" and len(nums) > 2 and bool((nums.diff().dropna() == 1).all())
    return ColumnProfile(name, dtype, int(s.nunique()), examples, is_index)


def profile_frame(df: pd.DataFrame) -> list[ColumnProfile]:
    return [profile_column(c, df[c]) for c in df.columns]
