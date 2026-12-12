import pandas as pd

from domaine.rules import balance_breaks

AMOUNT = pd.Series([-10.0, 50.0, -20.5, 5.0])
BALANCE = pd.Series([90.0, 140.0, 119.5, 124.5])


def test_consistent_statement_has_no_break():
    assert balance_breaks(AMOUNT, BALANCE) == []


def test_wrong_amount_breaks_once_and_wrong_balance_twice():
    assert balance_breaks(AMOUNT.replace(50.0, 500.0), BALANCE) == [1]
    assert balance_breaks(AMOUNT, BALANCE.replace(140.0, 14.0)) == [1, 2]


def test_missing_or_text_values_are_not_judged():
    assert balance_breaks(AMOUNT.astype(object).replace(50.0, "n/a"), BALANCE) == []
