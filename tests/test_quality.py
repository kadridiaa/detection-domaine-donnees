import pandas as pd

from domaine.validation import Anomaly, column_quality


def test_rows_are_counted_once_and_rules_touch_every_column():
    df = pd.DataFrame({"ht": ["10", "x", "30", "40"], "ttc": ["12", "", "36", "99"], "note": ["a", "b", "c", "d"]})
    q = column_quality(df, [Anomaly(1, "ht", "type", "x", ""), Anomaly(1, "ht", "pattern", "x", ""),
                            Anomaly(3, "ht,ttc", "rule", None, "ttc")])
    assert q.loc["ht", "conforme"] == 0.5
    assert q.loc["ttc", "conforme"] == 0.75 and q.loc["ttc", "renseigne"] == 0.75
    assert q.loc["note", "conforme"] == 1.0
    assert q.index[0] == "ht"


def test_column_name_containing_a_comma_is_kept_whole():
    df = pd.DataFrame({"montant, EUR": ["1", "2"]})
    q = column_quality(df, [Anomaly(0, "montant, EUR", "type", "1", "")])
    assert q.loc["montant, EUR", "conforme"] == 0.5
