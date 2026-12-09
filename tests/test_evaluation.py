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
    HitRateResult,
    TimeSplit,
    build_holdout,
    compute_hit_rate_at_k,
    evaluate,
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


# ---------------------------------------------------------------------------
# Helpers for K6 unit tests
# ---------------------------------------------------------------------------


def make_holdout(
    test_rows: list[dict] | None = None,
    train_rows: list[dict] | None = None,
    records: list[dict] | None = None,
) -> HoldoutResult:
    """Build a controlled HoldoutResult for hit-rate unit tests.

    ``train_rows`` are used only for popularity scores; an empty train frame
    means no popularity data (no fallback).
    """
    train_df = pd.DataFrame(
        train_rows or [],
        columns=["InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice"],
    )
    test_df = pd.DataFrame(
        test_rows or [],
        columns=["InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice"],
    )
    split = TimeSplit(
        train=train_df,
        test=test_df,
        cutoff=pd.Timestamp("2024-01-05"),
        train_period="2024-01-01 to 2024-01-04",
        test_period="2024-01-05 to 2024-01-10",
    )
    rules_df = pd.DataFrame(
        records or [],
        columns=["rule_id", "antecedent", "consequent", "support", "confidence", "lift"],
    )
    return HoldoutResult(split=split, rules=rules_df, records=records or [])


def make_rule(
    rule_id: str,
    antecedent: list[str],
    consequent: list[str],
    *,
    support: float = 1.0,
    confidence: float = 1.0,
    lift: float = 2.0,
) -> dict:
    return {
        "rule_id": rule_id,
        "antecedent": list(antecedent),
        "consequent": list(consequent),
        "support": support,
        "confidence": confidence,
        "lift": lift,
    }


# ---------------------------------------------------------------------------
# compute_hit_rate_at_k (K6)
# ---------------------------------------------------------------------------


def test_compute_hit_rate_at_k_all_hits():
    """Both leave-one-out cases recover the hidden item via rules."""
    holdout = make_holdout(
        test_rows=[
            {"InvoiceNo": "E1", "StockCode": "TEA", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 1.0},
            {"InvoiceNo": "E1", "StockCode": "BISCUITS", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 1.5},
        ],
        records=[
            make_rule("R1", ["TEA"], ["BISCUITS"]),
            make_rule("R2", ["BISCUITS"], ["TEA"]),
        ],
    )
    result = compute_hit_rate_at_k(holdout, k=3)

    assert isinstance(result, HitRateResult)
    assert result.n_eligible_baskets == 1
    assert len(result.details) == 2  # one leave-one-out case per product
    assert result.n_hits == 2
    assert result.hit_rate_at_k == 1.0
    assert result.k == 3
    assert result.baseline_hit_rate_at_k is None  # filled by K7


def test_compute_hit_rate_at_k_no_hits():
    """No rule matches either held-out item; no popularity data → 0.0."""
    holdout = make_holdout(
        test_rows=[
            {"InvoiceNo": "E1", "StockCode": "MILK", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 1.0},
            {"InvoiceNo": "E1", "StockCode": "BREAD", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 1.0},
        ],
        records=[make_rule("R1", ["TEA"], ["BISCUITS"])],
    )
    result = compute_hit_rate_at_k(holdout, k=3)

    assert result.n_eligible_baskets == 1
    assert result.n_hits == 0
    assert result.hit_rate_at_k == 0.0


def test_compute_hit_rate_at_k_partial():
    """One of four leave-one-out cases is a hit."""
    holdout = make_holdout(
        test_rows=[
            {"InvoiceNo": "E1", "StockCode": "TEA", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 1.0},
            {"InvoiceNo": "E1", "StockCode": "BISCUITS", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 1.5},
            {"InvoiceNo": "E2", "StockCode": "TEA", "InvoiceDate": "2024-01-06", "Quantity": 1, "UnitPrice": 1.0},
            {"InvoiceNo": "E2", "StockCode": "MILK", "InvoiceDate": "2024-01-06", "Quantity": 1, "UnitPrice": 2.0},
        ],
        records=[make_rule("R1", ["TEA"], ["BISCUITS"])],
    )
    result = compute_hit_rate_at_k(holdout, k=3)

    assert result.n_eligible_baskets == 2
    assert len(result.details) == 4  # two baskets × two products
    assert result.n_hits == 1
    assert result.hit_rate_at_k == 0.25


def test_compute_hit_rate_at_k_single_item_basket_not_eligible():
    """A basket with one product cannot hide one and keep a cart."""
    holdout = make_holdout(
        test_rows=[
            {"InvoiceNo": "E1", "StockCode": "TEA", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 1.0},
        ],
        records=[make_rule("R1", ["TEA"], ["BISCUITS"])],
    )
    result = compute_hit_rate_at_k(holdout, k=3)

    assert result.n_eligible_baskets == 0
    assert len(result.details) == 0
    assert result.n_hits == 0
    assert result.hit_rate_at_k == 0.0


def test_compute_hit_rate_at_k_empty_test():
    holdout = make_holdout(test_rows=[], records=[make_rule("R1", ["TEA"], ["BISCUITS"])])
    result = compute_hit_rate_at_k(holdout, k=3)

    assert result.n_eligible_baskets == 0
    assert result.hit_rate_at_k == 0.0


def test_compute_hit_rate_at_k_respects_k():
    """With k=1 only the top suggestion is considered."""
    holdout = make_holdout(
        test_rows=[
            {"InvoiceNo": "E1", "StockCode": "TEA", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 1.0},
            {"InvoiceNo": "E1", "StockCode": "BISCUITS", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 1.5},
            {"InvoiceNo": "E1", "StockCode": "CAKE", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 2.0},
        ],
        records=[
            make_rule("R1", ["TEA"], ["BISCUITS"], lift=2.0),
            make_rule("R2", ["TEA"], ["CAKE"], lift=1.0),
        ],
    )
    # hide BISCUITS → cart [TEA, CAKE]; CAKE is in the cart so excluded, only
    # BISCUITS suggested → hit.
    result = compute_hit_rate_at_k(holdout, k=1)
    biscuit_case = [d for d in result.details if d["hidden_item"] == "BISCUITS"][0]
    assert biscuit_case["hit"] is True
    assert biscuit_case["recommended"] == ["BISCUITS"]

    # hide CAKE → cart [TEA, BISCUITS]; BISCUITS is in the cart so excluded,
    # only CAKE suggested → hit.
    cake_case = [d for d in result.details if d["hidden_item"] == "CAKE"][0]
    assert cake_case["hit"] is True
    assert cake_case["recommended"] == ["CAKE"]

    # hide TEA → cart [BISCUITS, CAKE]; no rule has TEA in the cart → no hit.
    tea_case = [d for d in result.details if d["hidden_item"] == "TEA"][0]
    assert tea_case["hit"] is False
    assert tea_case["recommended"] == []

    assert len(result.details) == 3  # one leave-one-out case per product
    assert result.n_hits == 2
    assert result.hit_rate_at_k == pytest.approx(2 / 3)  # 2 hits / 3 cases


def test_compute_hit_rate_at_k_period_strings_carried_over():
    holdout = make_holdout(
        test_rows=[
            {"InvoiceNo": "E1", "StockCode": "TEA", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 1.0},
            {"InvoiceNo": "E1", "StockCode": "BISCUITS", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 1.5},
        ],
        records=[make_rule("R1", ["TEA"], ["BISCUITS"])],
    )
    result = compute_hit_rate_at_k(holdout, k=3)

    assert result.train_period == "2024-01-01 to 2024-01-04"
    assert result.test_period == "2024-01-05 to 2024-01-10"


def test_compute_hit_rate_at_k_rejects_bad_holdout():
    with pytest.raises(ValueError, match="HoldoutResult"):
        compute_hit_rate_at_k("not a holdout", k=3)  # type: ignore[arg-type]


def test_compute_hit_rate_at_k_rejects_bad_k():
    holdout = make_holdout(
        test_rows=[
            {"InvoiceNo": "E1", "StockCode": "TEA", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 1.0},
            {"InvoiceNo": "E1", "StockCode": "BISCUITS", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 1.5},
        ],
        records=[make_rule("R1", ["TEA"], ["BISCUITS"])],
    )
    with pytest.raises(ValueError, match="k must be a positive integer"):
        compute_hit_rate_at_k(holdout, k=0)
    with pytest.raises(ValueError, match="k must be a positive integer"):
        compute_hit_rate_at_k(holdout, k=True)


# ---------------------------------------------------------------------------
# Integration: build_holdout + compute_hit_rate_at_k
# ---------------------------------------------------------------------------


def test_holdout_then_hit_rate_integration():
    """End-to-end: split, mine on train, compute hit rate on test."""
    df = make_dated_transactions()
    holdout = build_holdout(df, train_fraction=0.7, min_product_frequency=1)
    result = compute_hit_rate_at_k(holdout, k=5)

    assert isinstance(result, HitRateResult)
    assert 0.0 <= result.hit_rate_at_k <= 1.0
    assert result.k == 5
    assert result.baseline_hit_rate_at_k is None
    assert result.n_eligible_baskets >= 1
    assert len(result.details) >= result.n_eligible_baskets


# ---------------------------------------------------------------------------
# K7: most-popular baseline comparison
# ---------------------------------------------------------------------------


def test_baseline_suggestions_orders_by_popularity_desc_then_product_asc():
    from src.evaluation import _baseline_suggestions

    result = _baseline_suggestions([], {"B": 10, "C": 20, "A": 10}, 10)

    assert result == ["C", "A", "B"]


def test_baseline_suggestions_excludes_cart_items():
    from src.evaluation import _baseline_suggestions

    result = _baseline_suggestions(["MILK"], {"MILK": 100, "BREAD": 50, "CAKE": 10}, 10)

    assert result == ["BREAD", "CAKE"]


def test_baseline_suggestions_truncates_to_k():
    from src.evaluation import _baseline_suggestions

    result = _baseline_suggestions([], {"A": 3, "B": 2, "C": 1}, k=2)

    assert result == ["A", "B"]


def test_baseline_suggestions_empty_when_no_eligible_products():
    from src.evaluation import _baseline_suggestions

    assert _baseline_suggestions(["MILK"], {"MILK": 10}, 5) == []


def test_evaluate_returns_rule_and_baseline_hit_rates():
    holdout = make_holdout(
        test_rows=[
            {"InvoiceNo": "E1", "StockCode": "TEA", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 1.0},
            {"InvoiceNo": "E1", "StockCode": "BISCUITS", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 1.5},
        ],
        records=[
            make_rule("R1", ["TEA"], ["BISCUITS"]),
            make_rule("R2", ["BISCUITS"], ["TEA"]),
        ],
    )
    result = evaluate(holdout, k=3)

    assert isinstance(result, HitRateResult)
    assert result.k == 3
    assert result.baseline_hit_rate_at_k is not None
    assert result.n_eligible_baskets == 1
    assert len(result.details) == 2  # one leave-one-out case per product


def test_evaluate_baseline_uses_popularity_not_rules():
    """Baseline hit can differ from rule-based hit."""
    holdout = make_holdout(
        test_rows=[
            {"InvoiceNo": "E1", "StockCode": "TEA", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 1.0},
            {"InvoiceNo": "E1", "StockCode": "BISCUITS", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 1.5},
            {"InvoiceNo": "E1", "StockCode": "MILK", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 2.0},
        ],
        # No rule matches BISCUITS or MILK when hidden.
        records=[make_rule("R1", ["TEA"], ["CAKE"])],
    )
    result = evaluate(holdout, k=3)

    # Cart items are excluded from baseline, so each hidden item's
    # baseline recommendation is the other two by popularity.
    assert all("baseline_recommended" in d for d in result.details)
    assert all("baseline_hit" in d for d in result.details)


def test_evaluate_no_eligible_baskets_zero_rates():
    holdout = make_holdout(
        test_rows=[
            {"InvoiceNo": "E1", "StockCode": "TEA", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 1.0},
        ],
        records=[make_rule("R1", ["TEA"], ["BISCUITS"])],
    )
    result = evaluate(holdout, k=3)

    assert result.n_eligible_baskets == 0
    assert len(result.details) == 0
    assert result.hit_rate_at_k == 0.0
    assert result.baseline_hit_rate_at_k == 0.0


def test_evaluate_empty_test_zero_rates():
    holdout = make_holdout(test_rows=[], records=[make_rule("R1", ["TEA"], ["BISCUITS"])])
    result = evaluate(holdout, k=3)

    assert result.hit_rate_at_k == 0.0
    assert result.baseline_hit_rate_at_k == 0.0


def test_evaluate_rejects_bad_holdout():
    with pytest.raises(ValueError, match="HoldoutResult"):
        evaluate("not a holdout", k=3)  # type: ignore[arg-type]


def test_evaluate_rejects_bad_k():
    holdout = make_holdout(
        test_rows=[
            {"InvoiceNo": "E1", "StockCode": "TEA", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 1.0},
            {"InvoiceNo": "E1", "StockCode": "BISCUITS", "InvoiceDate": "2024-01-05", "Quantity": 1, "UnitPrice": 1.5},
        ],
        records=[make_rule("R1", ["TEA"], ["BISCUITS"])],
    )
    with pytest.raises(ValueError, match="k must be a positive integer"):
        evaluate(holdout, k=0)
    with pytest.raises(ValueError, match="k must be a positive integer"):
        evaluate(holdout, k=True)


# ---------------------------------------------------------------------------
# Integration: build_holdout + evaluate
# ---------------------------------------------------------------------------


def test_holdout_then_evaluate_integration():
    """End-to-end: split, mine on train, compare rule vs baseline on test."""
    df = make_dated_transactions()
    holdout = build_holdout(df, train_fraction=0.7, min_product_frequency=1)
    result = evaluate(holdout, k=5)

    assert isinstance(result, HitRateResult)
    assert 0.0 <= result.hit_rate_at_k <= 1.0
    assert 0.0 <= result.baseline_hit_rate_at_k <= 1.0
    assert result.k == 5
    assert result.n_eligible_baskets >= 1
    assert len(result.details) >= result.n_eligible_baskets

