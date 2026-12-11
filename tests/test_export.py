from domaine.validation import Anomaly, to_frame


def test_to_frame_has_one_row_per_anomaly():
    df = to_frame([Anomaly(3, "montant", "type", "abc", "valeur non numérique"),
                   Anomaly(5, "tva", "out_of_domain", "120", "> max 100")])
    assert list(df.columns) == ["row", "column", "kind", "value", "detail"]
    assert df.row.tolist() == [3, 5] and df.kind.tolist() == ["type", "out_of_domain"]


def test_to_frame_keeps_columns_when_there_is_no_anomaly():
    df = to_frame([])
    assert df.empty and "detail" in df.columns
