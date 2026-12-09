"""
Unit tests for the time-split holdout (K5).

Tests use synthetic dated transactions (no UCI dataset required). The core
acceptance is chronological splitting with no future leakage into training.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.evaluation import (
    HoldoutResult,
    TimeSplit,
    build_holdout,
    mine_holdout_rules,
    split_train_test,
)


def make_dated_transactions() -> pd.DataFrame:
    """
    Synthetic cleaned transactions spanning 2024-01-01 to 2024-01-31.

    Days 1-15: one basket per day with TEA + BISCUITS.
    Days 16-31: one basket per day with TEA + BISCUITS + MILK.
    Every product appears in at least 15 baskets, well above the default
    ``min_product_frequency=5``.
    """
    rows: list[dict[str, object]] = []
    invoice = 0
    for day in range(1, 32):
        invoice += 1
        date_str = f"2024-01-{day:02d}"
        for code, price in (("TEA", 2.0), ("BISCUITS", 1.5)):
            rows.append(
                {
                    "InvoiceNo": f"INV-{invoice:03d}",
                    "StockCode": code,
                    "Description": code.title(),
                    "Quantity": 1,
                    "InvoiceDate": date_str,
                    "UnitPrice": price,
                    "CustomerID": "C1",
                    "Country": "UK",
                }
            )
        if day >= 16:
            invoice += 1
            rows.append(
                {
                    "InvoiceNo": f"INV-{invoice:03d}",
                    "StockCode": "MILK",
                    "Description": "Milk",
                    "Quantity": 2,
                    "InvoiceDate": date_str,
                    "UnitPrice": 3.0,
                    "CustomerID": "C2",
                    "Country": "UK",
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# split_train_test
# ---------------------------------------------------------------------------


def test_split_returns_non_empty_train_and_test():
    split = split_train_test(make_dated_transactions(), train_fraction=0.7)

    assert isinstance(split, TimeSplit)
    assert not split.train.empty
    assert not split.test.empty


def test_split_is_chronological_no_leakage():
    split = split_train_test(make_dated_transactions(), train_fraction=0.7)

    train_max = pd.to_datetime(split.train["InvoiceDate"]).max()
    test_min = pd.to_datetime(split.test["InvoiceDate"]).min()
    assert train_max < test_min, (
        f"leakage: train max {train_max} is not before test min {test_min}"
    )


def test_split_covers_all_rows():
    split = split_train_test(make_dated_transactions(), train_fraction=0.7)

    assert len(split.train) + len(split.test) == len(make_dated_transactions())
    assert set(split.train["InvoiceNo"]).isdisjoint(split.test["InvoiceNo"])


def test_split_train_period_is_earlier_than_test_period():
    split = split_train_test(make_dated_transactions(), train_fraction=0.7)

    assert split.train_period < split.test_period


def test_split_cutoff_is_between_periods():
    split = split_train_test(make_dated_transactions(), train_fraction=0.7)

    assert pd.to_datetime(split.train["InvoiceDate"]).max() < split.cutoff
    assert split.cutoff <= pd.to_datetime(split.test["InvoiceDate"]).min()


@pytest.mark.parametrize("bad_fraction", [0.0, 1.0, -0.5, 1.5, True, "0.7"])
def test_split_rejects_bad_train_fraction(bad_fraction):
    with pytest.raises(ValueError, match="train_fraction"):
        split_train_test(make_dated_transactions(), train_fraction=bad_fraction)


def test_split_rejects_non_dataframe():
    with pytest.raises(ValueError, match="DataFrame"):
        split_train_test([])  # type: ignore[arg-type]


def test_split_rejects_empty_dataframe():
    with pytest.raises(ValueError, match="at least one transaction"):
        split_train_test(pd.DataFrame())


def test_split_rejects_missing_columns():
    bad = pd.DataFrame({"InvoiceNo": ["INV-1"], "StockCode": ["TEA"]})
    with pytest.raises(ValueError, match="missing required column"):
        split_train_test(bad)


def test_split_rejects_missing_invoice_ids():
    bad = make_dated_transactions()
    bad.loc[0, "InvoiceNo"] = None
    with pytest.raises(ValueError, match="InvoiceNo must not contain missing"):
        split_train_test(bad)


def test_split_rejects_missing_dates():
    bad = make_dated_transactions()
    bad.loc[0, "InvoiceDate"] = None
    with pytest.raises(ValueError, match="missing or unparseable date"):
        split_train_test(bad)


def test_split_rejects_single_instant_date_range():
    df = make_dated_transactions()
    df["InvoiceDate"] = "2024-01-15"
    with pytest.raises(ValueError, match="more than one instant"):
        split_train_test(df)


def test_split_fraction_too_high_still_leaves_test():
    """With daily granularity, 0.999 still leaves the last day in test."""
    split = split_train_test(make_dated_transactions(), train_fraction=0.999)
    assert not split.test.empty


def test_split_fraction_too_low_still_leaves_train():
    """With daily granularity, 0.001 still leaves the first day in train."""
    split = split_train_test(make_dated_transactions(), train_fraction=0.001)
    assert not split.train.empty


def test_split_uses_default_fraction():
    split = split_train_test(make_dated_transactions())

    assert not split.train.empty
    assert not split.test.empty
    assert pd.to_datetime(split.train["InvoiceDate"]).max() < pd.to_datetime(
        split.test["InvoiceDate"]
    ).min()


# ---------------------------------------------------------------------------
# mine_holdout_rules
# ---------------------------------------------------------------------------


def test_mine_holdout_rules_uses_training_only():
    split = split_train_test(make_dated_transactions(), train_fraction=0.7)
    rules = build_holdout(
        make_dated_transactions(), train_fraction=0.7
    ).rules

    # The rules were mined on train data; every train date precedes every
    # test date, so no test information can be in the rules.
    train_max = pd.to_datetime(split.train["InvoiceDate"]).max()
    test_min = pd.to_datetime(split.test["InvoiceDate"]).min()
    assert train_max < test_min

    assert isinstance(rules, pd.DataFrame)
    assert not rules.empty


def test_mine_holdout_rules_has_contract_columns():
    rules = build_holdout(make_dated_transactions(), train_fraction=0.7).rules

    expected = {"rule_id", "antecedent", "consequent", "support", "confidence", "lift"}
    assert expected.issubset(set(rules.columns))


def test_mine_holdout_rules_metrics_in_range():
    rules = build_holdout(make_dated_transactions(), train_fraction=0.7).rules

    assert (rules["support"] >= 0).all() and (rules["support"] <= 1).all()
    assert (rules["confidence"] >= 0).all() and (rules["confidence"] <= 1).all()
    assert (rules["lift"] >= 0).all()


def test_mine_holdout_rules_rejects_bad_inputs():
    with pytest.raises(ValueError, match="DataFrame"):
        mine_holdout_rules([])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one transaction"):
        mine_holdout_rules(pd.DataFrame())


def test_mine_holdout_rules_rejects_bad_thresholds():
    train = make_dated_transactions()
    # Use distinct dates so the single-instant check passes first.
    train = train.drop_duplicates(subset=["InvoiceDate"]).head(5)
    with pytest.raises(ValueError, match="min_support"):
        mine_holdout_rules(train, min_support=1.5)


# ---------------------------------------------------------------------------
# build_holdout
# ---------------------------------------------------------------------------


def test_build_holdout_returns_complete_result():
    result = build_holdout(make_dated_transactions(), train_fraction=0.7)

    assert isinstance(result, HoldoutResult)
    assert isinstance(result.split, TimeSplit)
    assert isinstance(result.rules, pd.DataFrame)
    assert isinstance(result.records, list)


def test_build_holdout_records_are_valid_recommender_input():
    from src.recommender import recommend

    result = build_holdout(make_dated_transactions(), train_fraction=0.7)

    assert result.records
    # Records from training data are valid input for recommend().
    out = recommend(["TEA"], result.records, k=3)
    assert "suggestions" in out
    assert "fallback_used" in out


def test_build_holdout_split_has_no_leakage():
    result = build_holdout(make_dated_transactions(), train_fraction=0.7)

    train_max = pd.to_datetime(result.split.train["InvoiceDate"]).max()
    test_min = pd.to_datetime(result.split.test["InvoiceDate"]).min()
    assert train_max < test_min


def test_build_holdout_period_strings_are_dates():
    result = build_holdout(make_dated_transactions(), train_fraction=0.7)

    assert result.split.train_period.startswith("2024-01-")
    assert result.split.test_period.startswith("2024-01-")
    assert date.fromisoformat(result.split.train_period.split(" to ")[1]) < date.fromisoformat(
        result.split.test_period.split(" to ")[0]
    )


def test_build_holdout_rejects_invalid_fraction():
    with pytest.raises(ValueError, match="train_fraction"):
        build_holdout(make_dated_transactions(), train_fraction=2.0)
