import pandas as pd

from domaine.profiling import invisible_characters


def test_detects_each_kind_of_hidden_character():
    df = pd.DataFrame({"ville": ["Nice", "Nice ", "Saint  Laurent", "Nice ", "﻿Lyon", "Paris"]})
    r = invisible_characters(df)["ville"]
    assert r["valeurs touchées"] == 4
    assert r["par type"] == {"espaces au début ou à la fin": 1, "espaces doubles": 1,
                             "espace insécable": 1, "caractère de largeur nulle": 1}
    assert "'Nice '" in r["exemples"]


def test_clean_text_numeric_and_mixed_columns_are_ignored():
    df = pd.DataFrame({"nom": ["Alice", "Bob"], "x": [1.0, 2.0], "m": [3, None]})
    assert invisible_characters(df) == {}


def test_non_string_values_in_object_column_are_skipped():
    df = pd.DataFrame({"code": [12, "A1 ", None]})
    assert invisible_characters(df)["code"]["valeurs touchées"] == 1
