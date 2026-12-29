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


def profile_table(df: pd.DataFrame) -> pd.DataFrame:
    """Vue d'ensemble d'un fichier : une ligne par colonne, avec le taux de valeurs manquantes.

    Pratique avant la détection pour repérer d'un coup d'œil les colonnes vides
    ou presque, qu'il vaut mieux traiter à part."""
    rows = []
    for c in df.columns:
        # Une cellule vide ("") compte comme manquante, pas comme une valeur texte.
        missing = df[c].isna() | (df[c].astype(str).str.strip() == "")
        p = profile_column(c, df[c].mask(missing))
        rows.append({"colonne": c, "type": p.dtype, "valeurs_distinctes": p.n_unique,
                     "taux_manquant": round(float(missing.mean()), 3) if len(df) else 0.0,
                     "index_technique": p.is_row_index})
    return pd.DataFrame(rows)


def duplicate_columns(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Paires de colonnes au contenu identique (après normalisation texte).

    Utile avant la détection de domaine : une colonne copiée (ex. `email` et
    `email_contact`) ne doit être annotée qu'une fois.
    """
    norm = {c: df[c].astype("string").str.strip().str.lower().fillna("<NA>") for c in df.columns}
    seen: dict[int, list[str]] = {}
    pairs: list[tuple[str, str]] = []
    for c in df.columns:
        h = int(pd.util.hash_pandas_object(norm[c], index=False).sum())
        for other in seen.get(h, []):
            if norm[other].equals(norm[c]):
                pairs.append((other, c))
        seen.setdefault(h, []).append(c)
    return pairs


def constant_columns(df: pd.DataFrame, min_share: float = 1.0) -> dict[str, object]:
    """Colonnes (quasi) constantes : la valeur la plus fréquente couvre au moins
    `min_share` des valeurs renseignées. Renvoie {colonne: valeur dominante}.

    Une colonne vide ou constante (ex. `pays` toujours « FR ») n'apporte rien à
    l'annotation de domaine et fausse les scores de confiance : on la signale.
    Les colonnes entièrement vides sont renvoyées avec la valeur None.
    """
    if not 0 < min_share <= 1:
        raise ValueError("min_share doit être dans ]0, 1]")
    out: dict[str, object] = {}
    for c in df.columns:
        s = df[c].dropna()
        if s.empty:
            out[c] = None
            continue
        counts = s.astype("string").str.strip().value_counts()
        if counts.iloc[0] / len(s) >= min_share:
            out[c] = counts.index[0]
    return out


def candidate_keys(df: pd.DataFrame, max_missing: float = 0.0) -> list[str]:
    """Colonnes qui peuvent servir d'identifiant : valeurs toutes distinctes (après
    normalisation texte) et au plus `max_missing` de valeurs manquantes.

    Une clé (numéro client, référence de contrat) se reconnaît mieux à cette propriété
    qu'à son nom, et ses valeurs ne doivent pas être comparées à un domaine métier
    comme le reste. Les colonnes d'une seule ligne ne sont pas retenues.
    """
    if not 0 <= max_missing < 1:
        raise ValueError("max_missing doit être dans [0, 1[")
    keys = []
    for c in df.columns:
        s = df[c].astype("string").str.strip()
        s = s.mask(s == "")
        present = s.dropna()
        if len(present) < 2 or s.isna().mean() > max_missing:
            continue
        if present.str.lower().is_unique:
            keys.append(c)
    return keys


NULL_TOKENS = frozenset({"na", "n/a", "n.a.", "nan", "null", "none", "nil", "-", "--", "?",
                         "inconnu", "non renseigné", "non renseigne", "nr", "nc", "#n/a"})


def disguised_missing(df: pd.DataFrame, min_count: int = 1,
                      tokens: frozenset[str] = NULL_TOKENS) -> dict[str, dict[str, int]]:
    """Valeurs manquantes déguisées : textes comme « N/A », « null », « - » ou
    « non renseigné » que pandas lit comme de vraies valeurs. Laissées telles quelles,
    elles faussent la reconnaissance du domaine (un « - » n'est ni un code postal ni
    une date). Renvoie, par colonne, le nombre d'occurrences de chaque forme trouvée
    (comparaison sans casse ni espaces autour), en ne gardant que les formes vues au
    moins `min_count` fois."""
    if min_count < 1:
        raise ValueError("min_count doit valoir au moins 1")
    out: dict[str, dict[str, int]] = {}
    for c in df.columns:
        s = df[c].dropna().astype("string").str.strip()
        hits = s[s.str.lower().isin(tokens)]
        counts = {k: int(v) for k, v in hits.value_counts().items() if v >= min_count}
        if counts:
            out[c] = counts
    return out


def mixed_type_columns(df: pd.DataFrame, min_share: float = 0.8,
                       tokens: frozenset[str] = NULL_TOKENS, n_examples: int = 3) -> dict[str, dict]:
    """Colonnes surtout numériques qui contiennent quelques textes (« 12,5 », « 40 »,
    « quarante », « voir dossier »). pandas les lit alors entièrement comme du texte et la
    colonne perd son type : on la signale avant l'annotation, avec la part de valeurs
    numériques et quelques exemples des valeurs qui ne le sont pas. Les manquants déguisés
    (« N/A », « - »…) sont ignorés, ils sont déjà repérés par `disguised_missing`.
    Le séparateur décimal peut être un point ou une virgule."""
    if not 0 < min_share < 1:
        raise ValueError("min_share doit être dans ]0, 1[")
    out: dict[str, dict] = {}
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            continue
        s = df[c].dropna().astype("string").str.strip()
        s = s[(s != "") & ~s.str.lower().isin(tokens)]
        if s.empty:
            continue
        num = pd.to_numeric(s.str.replace(",", ".", regex=False).str.replace(r"\s", "", regex=True),
                            errors="coerce").notna()
        share = float(num.mean())
        if min_share <= share < 1:
            out[c] = {"part numérique": share, "non numériques": int((~num).sum()),
                      "exemples": tuple(s[~num].drop_duplicates().head(n_examples))}
    return out


def spelling_variants(df: pd.DataFrame, max_unique: int = 200, n_examples: int = 3) -> dict[str, list[tuple]]:
    """Valeurs d'une colonne catégorielle écrites de plusieurs façons (« Nice », « nice »,
    « Nice  », « NICE ») : une fois normalisées (espaces en trop, casse), elles sont
    identiques, mais un regroupement ou une jointure les compte comme des catégories
    différentes. Seules les colonnes texte avec au plus `max_unique` valeurs distinctes sont
    examinées (au-delà, ce sont des libellés libres). Renvoie, par colonne, les groupes de
    variantes triés du plus fréquent au moins fréquent."""
    if max_unique < 2:
        raise ValueError("max_unique doit être au moins 2")
    out: dict[str, list[tuple]] = {}
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            continue
        s = df[c].dropna().astype("string")
        if s.empty or s.nunique() > max_unique:
            continue
        key = s.str.strip().str.replace(r"\s+", " ", regex=True).str.casefold()
        groups = []
        for _, raw in s.groupby(key):
            counts = raw.value_counts()
            if len(counts) > 1:
                groups.append((int(counts.sum()), tuple(counts.index[:n_examples])))
        if groups:
            out[c] = [g[1] for g in sorted(groups, key=lambda g: -g[0])]
    return out


DATE_FORMATS = {
    "JJ/MM/AAAA": r"\d{2}/\d{2}/\d{4}",
    "AAAA-MM-JJ": r"\d{4}-\d{2}-\d{2}",
    "JJ-MM-AAAA": r"\d{2}-\d{2}-\d{4}",
    "JJ.MM.AAAA": r"\d{2}\.\d{2}\.\d{4}",
    "AAAAMMJJ": r"(?:19|20)\d{6}",
}


def mixed_date_formats(df: pd.DataFrame, min_share: float = 0.8, n_examples: int = 2) -> dict[str, dict[str, tuple]]:
    """Colonnes de dates écrites dans plusieurs formats (« 05/03/2026 » et « 2026-03-05 »).
    Lues telles quelles, une partie des dates est mal interprétée (jour et mois inversés)
    ou rejetée. Une colonne texte est examinée si au moins `min_share` de ses valeurs
    non vides suivent un des formats connus ; elle est signalée si plus d'un format
    apparaît. Renvoie, par colonne, les formats trouvés avec quelques exemples, du plus
    fréquent au moins fréquent."""
    if not 0 < min_share <= 1:
        raise ValueError("min_share doit être dans ]0, 1]")
    out: dict[str, dict[str, tuple]] = {}
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_datetime64_any_dtype(df[c]):
            continue
        s = df[c].dropna().astype("string").str.strip()
        s = s[s != ""]
        if s.empty:
            continue
        fmt = pd.Series(pd.NA, index=s.index, dtype="string")
        for name, pattern in DATE_FORMATS.items():
            fmt = fmt.mask(fmt.isna() & s.str.fullmatch(pattern), name)
        if fmt.notna().mean() < min_share or fmt.nunique() < 2:
            continue
        order = fmt.value_counts().index
        out[c] = {f: tuple(s[fmt == f].drop_duplicates().head(n_examples)) for f in order}
    return out


def lost_leading_zeros(df: pd.DataFrame, min_share: float = 0.5, n_examples: int = 3) -> dict[str, dict]:
    """Colonnes de codes lues comme des nombres qui ont perdu leur zéro initial : un code
    postal « 06200 » devient 6200, un code commune « 01053 » devient 1053. On examine les
    colonnes d'entiers positifs : si au moins `min_share` des valeurs ont la même longueur L
    et que d'autres n'ont que L - 1 chiffres, la colonne est signalée avec la longueur
    attendue, le nombre de valeurs touchées et des exemples réparés (zéro ajouté)."""
    if not 0 < min_share <= 1:
        raise ValueError("min_share doit être dans ]0, 1]")
    out: dict[str, dict] = {}
    for c in df.columns:
        s = df[c].dropna()
        if s.empty or not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        if (s < 0).any() or (s != s.round()).any():
            continue
        digits = s.astype("int64").astype(str)
        lengths = digits.str.len()
        top = lengths.value_counts()
        expected, share = int(top.index[0]), float(top.iloc[0] / len(lengths))
        short = digits[lengths == expected - 1]
        if expected >= 3 and share >= min_share and len(short):
            out[c] = {"longueur attendue": expected, "valeurs touchées": int(len(short)),
                      "exemples réparés": tuple(short.drop_duplicates().head(n_examples).str.zfill(expected))}
    return out


_FR_NUMBER = r"[-+]?\d{1,3}(?:[   ]\d{3})*,\d+|[-+]?\d+,\d+"


def decimal_comma_numbers(df: pd.DataFrame, min_share: float = 0.8, n_examples: int = 3) -> dict[str, dict]:
    """Colonnes de nombres écrits à la française (« 12,5 », « 1 234,56 ») et donc lues comme
    du texte : une moyenne ou une somme sur ces colonnes échoue ou les ignore. Une colonne
    texte est signalée si au moins `min_share` de ses valeurs non vides sont des nombres
    (virgule décimale, espaces de milliers éventuels, ou entiers) et qu'au moins une valeur
    utilise la virgule. Renvoie, par colonne, la part de valeurs convertibles, le nombre de
    valeurs à virgule et des exemples avec leur valeur convertie."""
    if not 0 < min_share <= 1:
        raise ValueError("min_share doit être dans ]0, 1]")
    out: dict[str, dict] = {}
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_datetime64_any_dtype(df[c]):
            continue
        s = df[c].dropna().astype("string").str.strip()
        s = s[s != ""]
        if s.empty:
            continue
        comma = s.str.fullmatch(_FR_NUMBER)
        integer = s.str.fullmatch(r"[-+]?\d+")
        share = float((comma | integer).mean())
        if share < min_share or not comma.any():
            continue
        ex = s[comma].drop_duplicates().head(n_examples)
        conv = ex.str.replace(r"[   ]", "", regex=True).str.replace(",", ".", regex=False).astype(float)
        out[c] = {"part numérique": share, "valeurs à virgule": int(comma.sum()),
                  "exemples": tuple(zip(ex, conv))}
    return out


_INVISIBLE = {
    "espaces au début ou à la fin": r"^\s|\s$",
    "espaces doubles": r"\S\s{2,}\S",
    "espace insécable": "[  ]",
    "caractère de largeur nulle": "[​‌‍⁠﻿]",
}


def invisible_characters(df: pd.DataFrame, n_examples: int = 3) -> dict[str, dict]:
    """Colonnes texte dont des valeurs contiennent des caractères qu'on ne voit pas à l'écran :
    espaces au début ou à la fin, espaces doubles, espaces insécables (copiés depuis Excel
    ou une page web) et caractères de largeur nulle (BOM, U+200B).

    Ces valeurs ont l'air identiques aux autres mais cassent les jointures, les GROUP BY
    et les filtres d'égalité (« Nice » ≠ « Nice »). Renvoie, par colonne, le nombre de
    valeurs touchées par type de problème et des exemples affichés avec `repr` pour
    rendre les caractères visibles."""
    out: dict[str, dict] = {}
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_datetime64_any_dtype(df[c]):
            continue
        s = df[c].dropna()
        s = s[s.map(lambda v: isinstance(v, str))].astype("string")
        if s.empty:
            continue
        counts, hit = {}, pd.Series(False, index=s.index)
        for label, pattern in _INVISIBLE.items():
            m = s.str.contains(pattern, regex=True)
            if m.any():
                counts[label] = int(m.sum())
                hit |= m
        if counts:
            out[c] = {"valeurs touchées": int(hit.sum()), "par type": counts,
                      "exemples": tuple(repr(v) for v in s[hit].drop_duplicates().head(n_examples))}
    return out


def unit_scale_errors(df: pd.DataFrame, factors: tuple[int, ...] = (100, 1000),
                      min_rows: int = 10, n_examples: int = 3) -> dict[str, dict]:
    """Valeurs numériques probablement saisies dans une autre unité : un montant en centimes
    au milieu d'euros (×100), des grammes au milieu de kilos (×1000), ou l'inverse.

    La plage « normale » d'une colonne est celle de ses valeurs absolues entre le 10e et le
    90e centile. Une valeur est signalée si elle sort franchement de cette plage (plus de
    3 fois au-dessus ou en dessous) et qu'une fois divisée ou multipliée par l'un des
    `factors` elle y retombe. Un z-score repère une valeur aberrante ; ce contrôle dit en
    plus quelle correction est plausible. Renvoie, par colonne, le nombre de valeurs
    touchées, le décompte par facteur (« ×100 », « ÷1000 »…) et des exemples
    (valeur, valeur corrigée)."""
    if any(f <= 1 for f in factors):
        raise ValueError("les facteurs doivent être > 1")
    out: dict[str, dict] = {}
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            continue
        s = df[c].dropna()
        s = s[s != 0]
        if len(s) < min_rows:
            continue
        a = s.abs().astype(float)
        lo, hi = a.quantile(0.10), a.quantile(0.90)
        far = (a > 3 * hi) | (a < lo / 3)
        counts: dict[str, int] = {}
        examples: list[tuple] = []
        for i in a[far].index:
            v = a[i]
            for f in sorted(factors):
                for label, fixed in ((f"×{f}", v / f), (f"÷{f}", v * f)):
                    if lo <= fixed <= hi:
                        counts[label] = counts.get(label, 0) + 1
                        if len(examples) < n_examples:
                            sign = -1 if s[i] < 0 else 1
                            examples.append((s[i], sign * fixed))
                        break
                else:
                    continue
                break
        if counts:
            out[c] = {"valeurs touchées": sum(counts.values()), "par facteur": counts,
                      "exemples": tuple(examples)}
    return out


def truncated_values(df: pd.DataFrame, min_len: int = 8, min_count: int = 3, spike: float = 5.0,
                     n_examples: int = 3) -> dict[str, dict]:
    """Colonnes texte dont des valeurs semblent coupées à une longueur fixe.

    Un export vers un champ VARCHAR(30) ou un ancien format à largeur fixe coupe les textes
    trop longs sans prévenir : « Rue de la République, Bât » au lieu de l'adresse complète.
    Signe distinctif : un pic de valeurs exactement à la longueur maximale de la colonne.
    Une colonne est signalée si au moins `min_count` valeurs distinctes ont la longueur
    maximale L (avec L >= `min_len`) et si elles sont `spike` fois plus nombreuses que la
    moyenne des longueurs L-3 à L-1. Seul le texte libre est visé : les valeurs à la limite
    doivent contenir des espaces, sinon il s'agit de codes à longueur fixe (IBAN, SIRET)."""
    out: dict[str, dict] = {}
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_datetime64_any_dtype(df[c]):
            continue
        s = df[c].dropna()
        s = s[s.map(lambda v: isinstance(v, str))].astype("string")
        if s.empty:
            continue
        lengths = s.str.len()
        L = int(lengths.max())
        at_max = s[lengths == L]
        if L < min_len or at_max.nunique() < min_count:
            continue
        if at_max.str.contains(" ", regex=False).mean() < 0.5:
            continue  # codes à longueur fixe (IBAN, SIRET, références) : pas du texte libre
        before = sum(int((lengths == L - k).sum()) for k in (1, 2, 3)) / 3
        if len(at_max) < spike * max(before, 1.0):
            continue
        out[c] = {"longueur max": L, "valeurs à la limite": int(len(at_max)),
                  "part": round(len(at_max) / len(s), 3),
                  "exemples": tuple(at_max.drop_duplicates().head(n_examples))}
    return out


SENTINEL_DATES = {
    (1, 1, 1): "date minimale (0001-01-01)",
    (1899, 12, 30): "zéro d'Excel (1899-12-30)",
    (1900, 1, 1): "date par défaut (1900-01-01)",
    (1970, 1, 1): "origine Unix (1970-01-01)",
    (2999, 12, 31): "fin de validité (2999-12-31)",
    (9999, 12, 31): "fin de validité (9999-12-31)",
}
_DATE_PARTS = {  # format -> regex avec groupes nommés
    "AAAA-MM-JJ": r"(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})(?:[ T].*)?",
    "JJ/MM/AAAA": r"(?P<d>\d{2})/(?P<m>\d{2})/(?P<y>\d{4})(?: .*)?",
    "JJ-MM-AAAA": r"(?P<d>\d{2})-(?P<m>\d{2})-(?P<y>\d{4})(?: .*)?",
    "JJ.MM.AAAA": r"(?P<d>\d{2})\.(?P<m>\d{2})\.(?P<y>\d{4})(?: .*)?",
}


def sentinel_dates(df: pd.DataFrame, min_share: float = 0.8, future_year: int = 2100) -> dict[str, dict[str, int]]:
    """Dates factices qui remplacent une date inconnue : 1900-01-01 ou 1970-01-01 mis par
    défaut, 1899-12-30 (cellule Excel vide convertie), 9999-12-31 pour « sans date de fin ».
    Elles passent tous les contrôles de format mais faussent les âges, les durées et les
    tris. Une colonne est examinée si au moins `min_share` de ses valeurs non vides sont des
    dates (colonne datetime ou texte dans un format connu) ; on compte chaque date factice
    et les autres dates après `future_year`. Renvoie, par colonne, le nombre de chaque cas."""
    if not 0 < min_share <= 1:
        raise ValueError("min_share doit être dans ]0, 1]")
    out: dict[str, dict[str, int]] = {}
    for c in df.columns:
        col = df[c].dropna()
        if col.empty or pd.api.types.is_numeric_dtype(col):
            continue
        if pd.api.types.is_datetime64_any_dtype(col):
            parts = pd.DataFrame({"y": col.dt.year, "m": col.dt.month, "d": col.dt.day})
        else:
            s = col.astype("string").str.strip()
            s = s[s != ""]
            if s.empty:
                continue
            parts = pd.DataFrame(index=s.index, columns=["y", "m", "d"], dtype="float")
            for pattern in _DATE_PARTS.values():
                got = s.str.extract(f"^{pattern}$").astype("float")
                parts = parts.fillna(got[["y", "m", "d"]])
            ok = parts["m"].between(1, 12) & parts["d"].between(1, 31)
            if ok.mean() < min_share:
                continue
            parts = parts[ok]
        counts: dict[str, int] = {}
        keys = list(zip(parts["y"].astype(int), parts["m"].astype(int), parts["d"].astype(int)))
        for key in keys:
            label = SENTINEL_DATES.get(key) or (f"après {future_year}" if key[0] > future_year else None)
            if label:
                counts[label] = counts.get(label, 0) + 1
        if counts:
            out[c] = dict(sorted(counts.items(), key=lambda kv: -kv[1]))
    return out


def _nines(k: int) -> int:
    return int("9" * k)


SENTINEL_NUMBERS = frozenset([-1] + [s * _nines(k) for k in range(2, 8) for s in (1, -1)])


def sentinel_numbers(df: pd.DataFrame, min_count: int = 3,
                     candidates: frozenset[int] = SENTINEL_NUMBERS) -> dict[str, dict[int, int]]:
    """Codes numériques mis à la place d'une valeur inconnue : -1, 99, 999, 9999, -999…
    Un âge à 999 ou un montant à -1 passe le contrôle de type mais fausse moyennes et
    sommes. Une valeur candidate est signalée si elle apparaît au moins `min_count` fois
    et se trouve hors de l'étendue des autres valeurs de la colonne (au-dessus du maximum,
    au-dessous du minimum, ou négative dans une colonne sinon positive). Les colonnes non
    numériques sont ignorées. Renvoie, par colonne, le nombre d'occurrences de chaque code."""
    if min_count < 1:
        raise ValueError("min_count doit valoir au moins 1")
    out: dict[str, dict[int, int]] = {}
    for c in df.columns:
        s = pd.to_numeric(df[c], errors="coerce") if not pd.api.types.is_bool_dtype(df[c]) else None
        if s is None or s.notna().mean() < 0.8 or df[c].notna().sum() == 0:
            continue
        s = s.dropna()
        is_cand = s.isin(list(candidates))
        rest = s[~is_cand]
        if rest.empty:
            continue
        lo, hi = rest.min(), rest.max()
        counts: dict[int, int] = {}
        for v, n in s[is_cand].value_counts().items():
            if n >= min_count and (v > hi or v < lo):
                counts[int(v)] = int(n)
        if counts:
            out[c] = dict(sorted(counts.items(), key=lambda kv: -kv[1]))
    return out
