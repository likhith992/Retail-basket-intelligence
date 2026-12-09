"""
Unit tests for equal-length time-window construction (P3).

These tests use synthetic transactions only, so they do not depend on the UCI
data file. The real-data smoke run is done separately after implementation.
"""

import copy
from pathlib import Path

import pandas as pd
import pytest

from src.mining import make_rule_id
from src.time_compare import (
    DEFAULT_MIN_BASKETS,
    DEFAULT_N_WINDOWS,
    DEFAULT_PRECOMPUTED_PATH,
    DEFAULT_STABLE_RATIO,
    DEFAULT_WINDOW_MIN_SUPPORT,
    LIFECYCLE_LABELS,
    MATCH_SUMMARY_COLUMNS,
    PRECOMPUTED_SCHEMA_VERSION,
    WINDOW_COLUMNS,
    WINDOW_RULE_COLUMNS,
    PrecomputedRuleStore,
    assign_windows,
    build_precomputed_store,
    label_rule_lifecycles,
    load_precomputed_rules,
    load_precomputed_store,
    make_time_windows,
    match_rules_across_windows,
    mine_window_rules,
    precompute_rules,
    precomputed_store_available,
    save_precomputed_store,
    split_windows,
)


def make_transactions(dates, invoices=None) -> pd.DataFrame:
    """Build a minimal cleaned-transaction frame."""
    dates = pd.to_datetime(dates)
    if invoices is None:
        invoices = [f"INV{index:03d}" for index in range(len(dates))]
    return pd.DataFrame({"InvoiceNo": invoices, "InvoiceDate": dates})


def make_windowed_transactions() -> pd.DataFrame:
    """Build three windows with overlapping and window-specific rules."""
    rows: list[dict[str, object]] = []

    def add(invoice: str, date: str, stockcodes: list[str]) -> None:
        for stockcode in stockcodes:
            rows.append(
                {
                    "InvoiceNo": invoice,
                    "StockCode": stockcode,
                    "InvoiceDate": date,
                }
            )

    # W01: 6 TEA + BISCUITS, 4 MILK.
    for index in range(6):
        add(f"W1-{index:02d}", "2024-01-01 10:00", ["TEA", "BISCUITS"])
    for index in range(4):
        add(f"W1-M{index}", "2024-01-01 10:00", ["MILK"])

    # W02: 6 COFFEE + CAKE, 4 MILK.
    for index in range(6):
        add(f"W2-{index:02d}", "2024-03-01 10:00", ["COFFEE", "CAKE"])
    for index in range(4):
        add(f"W2-M{index}", "2024-03-01 10:00", ["MILK"])

    # W03: 5 TEA + BISCUITS, 5 BREAD + BUTTER.
    for index in range(5):
        add(f"W3-{index:02d}", "2024-05-01 10:00", ["TEA", "BISCUITS"])
    for index in range(5):
        add(f"W3-B{index}", "2024-05-01 10:00", ["BREAD", "BUTTER"])

    return pd.DataFrame(rows)


def canonical(items) -> list[str]:
    """Canonicalize a rule side for assertions."""
    return sorted(items)


def get_rule_row(
    frame: pd.DataFrame,
    antecedent: list[str],
    consequent: list[str],
):
    """Return the single cross-window row for a rule."""
    matches = frame[
        frame["antecedent"].apply(lambda items: canonical(items) == antecedent)
        & frame["consequent"].apply(
            lambda items: canonical(items) == consequent
        )
    ]
    assert len(matches) == 1, (
        f"expected one {antecedent} -> {consequent} row, got {len(matches)}"
    )
    return matches.iloc[0]


def get_window_rule(
    frame: pd.DataFrame,
    window: str,
    antecedent: list[str],
    consequent: list[str],
):
    """Return the single per-window row for a rule."""
    subset = frame[frame["window"] == window]
    return get_rule_row(subset, antecedent, consequent)


def make_p4_rules() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(transactions, windows)`` for the P4 fixture."""
    transactions = make_windowed_transactions()
    windows = make_time_windows(transactions, n_windows=3, min_baskets=1)
    return transactions, windows


def mine_p4_rules(
    transactions: pd.DataFrame,
    windows: pd.DataFrame,
    *,
    algorithm: str = "apriori",
) -> pd.DataFrame:
    """Mine the P4 fixture with deliberately low synthetic thresholds."""
    return mine_window_rules(
        transactions,
        windows,
        min_support=0.5,
        min_confidence=0.5,
        min_lift=1.0,
        max_len=3,
        min_product_frequency=1,
        algorithm=algorithm,
    )


def make_lifecycle_frame(patterns: dict[str, list[bool]]) -> pd.DataFrame:
    """Build a realistic cross-window frame from presence patterns."""
    labels = [
        f"W{index:02d}"
        for index in range(1, len(next(iter(patterns.values()))) + 1)
    ]
    rows: list[dict[str, object]] = []
    for rule_id, presence in patterns.items():
        present = [
            label for label, value in zip(labels, presence) if value
        ]
        rows.append(
            {
                "rule_id": rule_id,
                "antecedent": [rule_id],
                "consequent": ["TARGET"],
                **{
                    label: value
                    for label, value in zip(labels, presence)
                },
                "appearances": len(present),
                "windows_present": present,
                "first_window": present[0] if present else None,
                "last_window": present[-1] if present else None,
                "mean_support": 0.1,
                "mean_confidence": 0.8,
                "mean_lift": 2.0,
                "max_lift": 2.0,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Window table shape and boundaries
# ---------------------------------------------------------------------------


def test_defaults_and_contract_columns():
    assert DEFAULT_N_WINDOWS == 12
    assert DEFAULT_MIN_BASKETS == 50
    assert WINDOW_COLUMNS == (
        "window",
        "start",
        "end",
        "basket_count",
        "included",
        "reason",
    )


def test_equal_length_windows_and_columns():
    dates = pd.date_range("2024-01-01", "2024-04-30 12:00", periods=40)
    df = make_transactions(dates)

    windows = make_time_windows(df, n_windows=4, min_baskets=1)

    assert list(windows.columns) == list(WINDOW_COLUMNS)
    assert len(windows) == 4
    assert windows["window"].tolist() == ["W01", "W02", "W03", "W04"]
    assert windows.iloc[0]["start"] == dates.min()
    assert windows.iloc[-1]["end"] > dates.max()
    assert windows["start"].is_monotonic_increasing

    for index in range(1, len(windows)):
        assert windows.iloc[index]["start"] == windows.iloc[index - 1]["end"]

    durations = windows["end"] - windows["start"]
    assert (durations - durations.iloc[0]).abs().max() <= pd.Timedelta(
        microseconds=1
    )


def test_half_open_boundaries_and_last_timestamp():
    """A timestamp exactly on an edge belongs to the later window."""
    midpoint = pd.Timestamp("2024-01-16 00:00:00")
    dates = [
        pd.Timestamp("2024-01-01 00:00:00"),
        midpoint - pd.Timedelta(nanoseconds=1),
        midpoint,
        pd.Timestamp("2024-01-31 00:00:00"),
    ]
    df = make_transactions(dates)

    windows = make_time_windows(df, n_windows=2, min_baskets=1)
    assigned = assign_windows(df, windows)

    assert windows.iloc[0]["end"] == midpoint
    assert assigned["window"].tolist() == ["W01", "W01", "W02", "W02"]
    assert windows.iloc[-1]["end"] > dates[-1]


def test_labels_pad_to_stable_width():
    dates = pd.date_range("2024-01-01", periods=100, freq="D")
    df = make_transactions(dates)

    windows = make_time_windows(df, n_windows=100, min_baskets=1)

    assert windows.iloc[0]["window"] == "W001"
    assert windows.iloc[-1]["window"] == "W100"


# ---------------------------------------------------------------------------
# Basket counting and undersized windows
# ---------------------------------------------------------------------------


def test_basket_count_uses_unique_invoices():
    dates = [
        "2024-01-01 00:00",
        "2024-01-01 00:01",
        "2024-02-01 00:00",
        "2024-02-01 00:01",
        "2024-02-01 00:02",
    ]
    invoices = ["A", "A", "B", "C", "C"]
    df = make_transactions(dates, invoices)

    windows = make_time_windows(df, n_windows=2, min_baskets=1)

    assert windows["basket_count"].tolist() == [1, 2]


def test_undersized_windows_are_flagged_not_dropped():
    dates = ["2024-01-01 00:00", "2024-01-01 00:01", "2024-02-01 00:00"]
    invoices = ["A", "B", "C"]
    df = make_transactions(dates, invoices)

    windows = make_time_windows(df, n_windows=2, min_baskets=2)

    assert windows["basket_count"].tolist() == [2, 1]
    assert windows["included"].tolist() == [True, False]
    assert windows["reason"].tolist() == ["", "undersized"]
    assert len(windows) == 2


def test_zero_basket_windows_are_kept_and_flagged():
    dates = ["2024-01-01 00:00", "2024-01-31 00:00"]
    df = make_transactions(dates)

    windows = make_time_windows(df, n_windows=5, min_baskets=1)

    assert len(windows) == 5
    assert windows["basket_count"].tolist() == [1, 0, 0, 0, 1]
    assert windows["included"].tolist() == [True, False, False, False, True]
    assert set(windows["reason"]) == {"", "undersized"}


# ---------------------------------------------------------------------------
# Assigning and splitting transactions
# ---------------------------------------------------------------------------


def test_assign_windows_maps_every_transaction():
    dates = pd.date_range("2024-01-01", "2024-03-31", periods=30)
    df = make_transactions(dates)
    windows = make_time_windows(df, n_windows=3, min_baskets=1)

    assigned = assign_windows(df, windows)

    assert "window" in assigned.columns
    assert len(assigned) == len(df)
    assert assigned["window"].notna().all()
    assert set(assigned["window"]) <= set(windows["window"])


def test_assign_windows_rejects_dates_outside_range():
    df = make_transactions(["2024-01-01", "2024-01-31"])
    windows = make_time_windows(df, n_windows=2, min_baskets=1)
    outside = make_transactions(["2023-12-01"])

    with pytest.raises(ValueError, match="outside the window range"):
        assign_windows(outside, windows)


def test_split_windows_returns_only_included_windows():
    dates = ["2024-01-01 00:00", "2024-01-01 00:01", "2024-02-01 00:00"]
    invoices = ["A", "B", "C"]
    df = make_transactions(dates, invoices)
    windows = make_time_windows(df, n_windows=2, min_baskets=2)

    split = split_windows(df, windows)

    assert list(split) == ["W01"]
    assert len(split["W01"]) == 2
    assert split["W01"]["window"].tolist() == ["W01", "W01"]


def test_split_windows_returns_empty_dict_when_none_included():
    df = make_transactions(["2024-01-01", "2024-02-01"])
    windows = make_time_windows(df, n_windows=2, min_baskets=10)

    assert split_windows(df, windows) == {}


def test_assign_windows_rejects_non_contiguous_windows():
    df = make_transactions(["2024-01-01", "2024-01-31"])
    windows = make_time_windows(df, n_windows=2, min_baskets=1)
    broken = windows.copy()
    broken.loc[1, "start"] = broken.loc[1, "start"] + pd.Timedelta(days=1)

    with pytest.raises(ValueError, match="contiguous"):
        assign_windows(df, broken)


# ---------------------------------------------------------------------------
# Validation, immutability and determinism
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_windows": 1}, "n_windows"),
        ({"n_windows": 0}, "n_windows"),
        ({"n_windows": 2.5}, "n_windows"),
        ({"n_windows": True}, "n_windows"),
        ({"min_baskets": 0}, "min_baskets"),
        ({"min_baskets": -1}, "min_baskets"),
        ({"min_baskets": 1.5}, "min_baskets"),
        ({"min_baskets": True}, "min_baskets"),
    ],
)
def test_invalid_parameters_raise(kwargs, message):
    df = make_transactions(["2024-01-01", "2024-02-01"])

    with pytest.raises(ValueError, match=message):
        make_time_windows(df, **kwargs)


def test_non_dataframe_and_empty_inputs_raise():
    with pytest.raises(ValueError, match="DataFrame"):
        make_time_windows("not a dataframe")

    with pytest.raises(ValueError, match="at least one transaction"):
        make_time_windows(pd.DataFrame(columns=["InvoiceNo", "InvoiceDate"]))


def test_missing_required_columns_raise():
    with pytest.raises(ValueError, match="InvoiceDate"):
        make_time_windows(pd.DataFrame({"InvoiceNo": ["A"]}))

    with pytest.raises(ValueError, match="InvoiceNo"):
        make_time_windows(pd.DataFrame({"InvoiceDate": ["2024-01-01"]}))


def test_bad_dates_raise():
    unparseable = pd.DataFrame(
        {"InvoiceNo": ["A", "B"], "InvoiceDate": ["2024-01-01", "not-a-date"]}
    )
    with pytest.raises(ValueError, match="unparseable"):
        make_time_windows(unparseable)

    missing = pd.DataFrame(
        {"InvoiceNo": ["A"], "InvoiceDate": [pd.NaT]}
    )
    with pytest.raises(ValueError, match="unparseable"):
        make_time_windows(missing)


def test_missing_invoice_ids_raise():
    df = pd.DataFrame(
        {"InvoiceNo": [None, "B"], "InvoiceDate": ["2024-01-01", "2024-01-02"]}
    )
    with pytest.raises(ValueError, match="missing values"):
        make_time_windows(df)


def test_too_short_date_range_raises():
    df = make_transactions(["2024-01-01 00:00"])

    with pytest.raises(ValueError, match="too short"):
        make_time_windows(df, n_windows=12)


def test_input_dataframe_is_not_mutated():
    df = make_transactions(["2024-01-01", "2024-02-01"])
    original = df.copy(deep=True)

    windows = make_time_windows(df, n_windows=2, min_baskets=1)
    assign_windows(df, windows)

    pd.testing.assert_frame_equal(df, original)


def test_output_is_deterministic():
    df = make_transactions(pd.date_range("2024-01-01", "2024-03-31", periods=20))

    first = make_time_windows(df, n_windows=4, min_baskets=1)
    second = make_time_windows(df, n_windows=4, min_baskets=1)

    pd.testing.assert_frame_equal(first, second)


# ---------------------------------------------------------------------------
# P4: per-window mining and cross-window matching
# ---------------------------------------------------------------------------


def test_window_mining_uses_a_manageable_default_support():
    assert DEFAULT_WINDOW_MIN_SUPPORT == 0.025


def test_mine_window_rules_columns_and_window_counts():
    transactions, windows = make_p4_rules()

    rules = mine_p4_rules(transactions, windows)

    assert list(rules.columns) == list(WINDOW_RULE_COLUMNS)
    assert set(rules["window"]) == {"W01", "W02", "W03"}
    assert rules.groupby("window").size().to_dict() == {
        "W01": 2,
        "W02": 2,
        "W03": 4,
    }


def test_each_window_uses_the_same_thresholds_but_own_metrics():
    transactions, windows = make_p4_rules()
    rules = mine_p4_rules(transactions, windows)

    w01 = get_window_rule(rules, "W01", ["TEA"], ["BISCUITS"])
    w03 = get_window_rule(rules, "W03", ["TEA"], ["BISCUITS"])

    assert w01["support"] == pytest.approx(0.6)
    assert w03["support"] == pytest.approx(0.5)
    assert w01["confidence"] == pytest.approx(1.0)
    assert w03["confidence"] == pytest.approx(1.0)
    assert w01["lift"] == pytest.approx(1.0 / 0.6)
    assert w03["lift"] == pytest.approx(2.0)


def test_match_rules_records_presence_and_summary():
    transactions, windows = make_p4_rules()
    rules = mine_p4_rules(transactions, windows)

    matrix = match_rules_across_windows(rules, windows)

    expected_columns = [
        *MATCH_SUMMARY_COLUMNS[:3],
        "W01",
        "W02",
        "W03",
        *MATCH_SUMMARY_COLUMNS[3:],
    ]
    assert list(matrix.columns) == expected_columns
    assert len(matrix) == 6

    tea = get_rule_row(matrix, ["TEA"], ["BISCUITS"])
    assert tea["rule_id"] == make_rule_id(["TEA"], ["BISCUITS"])
    assert [bool(tea[label]) for label in ("W01", "W02", "W03")] == [
        True,
        False,
        True,
    ]
    assert int(tea["appearances"]) == 2
    assert tea["windows_present"] == ["W01", "W03"]
    assert tea["first_window"] == "W01"
    assert tea["last_window"] == "W03"
    assert tea["mean_support"] == pytest.approx((0.6 + 0.5) / 2)
    assert tea["mean_lift"] == pytest.approx((1.0 / 0.6 + 2.0) / 2)
    assert tea["max_lift"] == pytest.approx(2.0)

    reverse = get_rule_row(matrix, ["BISCUITS"], ["TEA"])
    assert reverse["rule_id"] != tea["rule_id"]

    emerging = get_rule_row(matrix, ["BREAD"], ["BUTTER"])
    assert [bool(emerging[label]) for label in ("W01", "W02", "W03")] == [
        False,
        False,
        True,
    ]
    assert int(emerging["appearances"]) == 1
    assert emerging["first_window"] == "W03"
    assert emerging["last_window"] == "W03"

    coffee = get_rule_row(matrix, ["COFFEE"], ["CAKE"])
    assert [bool(coffee[label]) for label in ("W01", "W02", "W03")] == [
        False,
        True,
        False,
    ]


def test_match_recomputes_rule_id_from_antecedent_and_consequent():
    transactions, windows = make_p4_rules()
    rules = mine_p4_rules(transactions, windows)
    tampered = rules.copy()
    tampered["rule_id"] = "R-000000000000"

    matrix = match_rules_across_windows(tampered, windows)

    assert len(matrix) == 6
    tea = get_rule_row(matrix, ["TEA"], ["BISCUITS"])
    assert tea["rule_id"] == make_rule_id(["TEA"], ["BISCUITS"])
    assert int(tea["appearances"]) == 2


def test_match_without_windows_derives_labels_from_rules():
    transactions, windows = make_p4_rules()
    rules = mine_p4_rules(transactions, windows)

    matrix = match_rules_across_windows(rules)

    assert list(matrix.columns)[3:6] == ["W01", "W02", "W03"]
    tea = get_rule_row(matrix, ["TEA"], ["BISCUITS"])
    assert [bool(tea[label]) for label in ("W01", "W02", "W03")] == [
        True,
        False,
        True,
    ]


def test_match_keeps_presence_columns_for_zero_rule_windows():
    transactions, _ = make_p4_rules()
    windows = make_time_windows(transactions, n_windows=4, min_baskets=1)
    rules = mine_p4_rules(transactions, windows)

    matrix = match_rules_across_windows(rules, windows)

    assert "W03" in matrix.columns
    assert "W04" in matrix.columns
    assert not matrix["W03"].any()
    assert matrix["W04"].any()


def test_empty_mining_and_matching_keep_contract_columns():
    transactions, windows = make_p4_rules()

    rules = mine_window_rules(
        transactions,
        windows,
        min_support=0.99,
        min_product_frequency=1,
    )
    matrix = match_rules_across_windows(rules, windows)

    assert rules.empty
    assert list(rules.columns) == list(WINDOW_RULE_COLUMNS)
    assert matrix.empty
    assert "W01" in matrix.columns
    assert matrix["W01"].dtype == bool
    assert matrix["appearances"].dtype == "int64"
    assert matrix["mean_lift"].dtype == "float64"


def test_mine_window_rules_validation():
    transactions, windows = make_p4_rules()

    with pytest.raises(ValueError, match="StockCode"):
        mine_window_rules(transactions.drop(columns=["StockCode"]), windows)

    with pytest.raises(ValueError, match="min_product_frequency"):
        mine_window_rules(transactions, windows, min_product_frequency=0)

    with pytest.raises(ValueError, match="min_product_frequency"):
        mine_window_rules(transactions, windows, min_product_frequency=True)

    with pytest.raises(ValueError, match="min_support"):
        mine_window_rules(transactions, windows, min_support=1.5)

    with pytest.raises(ValueError, match="included"):
        mine_window_rules(transactions, windows.drop(columns=["included"]))


def test_match_rules_validation():
    transactions, windows = make_p4_rules()
    rules = mine_p4_rules(transactions, windows)

    with pytest.raises(ValueError, match="DataFrame"):
        match_rules_across_windows("not a dataframe")

    with pytest.raises(ValueError, match="consequent"):
        match_rules_across_windows(rules.drop(columns=["consequent"]))

    with pytest.raises(ValueError, match="DataFrame"):
        match_rules_across_windows(rules, "not a dataframe")

    unknown = rules.copy()
    unknown.loc[unknown.index[0], "window"] = "W99"
    with pytest.raises(ValueError, match="unknown window"):
        match_rules_across_windows(unknown, windows)

    non_numeric = rules.copy()
    non_numeric["support"] = non_numeric["support"].astype(str)
    with pytest.raises(ValueError, match="numeric"):
        match_rules_across_windows(non_numeric, windows)

    missing_metric = rules.copy()
    missing_metric.loc[missing_metric.index[0], "lift"] = float("nan")
    with pytest.raises(ValueError, match="missing values"):
        match_rules_across_windows(missing_metric, windows)

    duplicate = pd.concat([rules, rules.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        match_rules_across_windows(duplicate, windows)


def test_p4_inputs_are_not_mutated():
    transactions, windows = make_p4_rules()
    transactions_before = transactions.copy(deep=True)
    windows_before = windows.copy(deep=True)

    rules = mine_p4_rules(transactions, windows)

    pd.testing.assert_frame_equal(transactions, transactions_before)
    pd.testing.assert_frame_equal(windows, windows_before)

    rules_before = rules.copy(deep=True)
    match_rules_across_windows(rules, windows)
    pd.testing.assert_frame_equal(rules, rules_before)


def test_p4_output_is_deterministic():
    transactions, windows = make_p4_rules()

    first_rules = mine_p4_rules(transactions, windows)
    second_rules = mine_p4_rules(transactions, windows)
    pd.testing.assert_frame_equal(first_rules, second_rules)

    first_matrix = match_rules_across_windows(first_rules, windows)
    second_matrix = match_rules_across_windows(second_rules, windows)
    pd.testing.assert_frame_equal(first_matrix, second_matrix)


# ---------------------------------------------------------------------------
# P5: lifecycle labels
# ---------------------------------------------------------------------------


def test_lifecycle_uses_all_four_labels():
    frame = make_lifecycle_frame(
        {
            "R-stable": [True] * 6,
            "R-mostly": [True, True, True, True, True, False],
            "R-emerging": [False, False, False, False, True, True],
            "R-fading": [True, True, False, False, False, False],
            "R-seasonal": [True, False, True, False, False, True],
            "R-middle": [False, False, True, False, False, False],
        }
    )

    labeled = label_rule_lifecycles(frame)
    labels = dict(zip(labeled["rule_id"], labeled["lifecycle"]))

    assert labels == {
        "R-stable": "stable",
        "R-mostly": "fading",
        "R-emerging": "emerging",
        "R-fading": "fading",
        "R-seasonal": "seasonal",
        "R-middle": "seasonal",
    }
    assert set(labeled["lifecycle"]) == set(LIFECYCLE_LABELS)
    assert list(labeled.columns)[-1] == "lifecycle"


def test_lifecycle_stable_ratio_is_configurable():
    assert DEFAULT_STABLE_RATIO == 0.75
    frame = make_lifecycle_frame(
        {"R-border": [True, False, True, False, False, True]}
    )

    default = label_rule_lifecycles(frame)
    relaxed = label_rule_lifecycles(frame, stable_ratio=0.5)
    strict = label_rule_lifecycles(frame, stable_ratio=1.0)

    assert default.iloc[0]["lifecycle"] == "seasonal"
    assert relaxed.iloc[0]["lifecycle"] == "stable"
    assert strict.iloc[0]["lifecycle"] == "seasonal"


def test_lifecycle_ignores_excluded_windows():
    frame = make_lifecycle_frame(
        {
            "R-edge": [True, False, True],
            "R-hidden": [False, False, True],
        }
    )
    windows = pd.DataFrame(
        {
            "window": ["W01", "W02", "W03"],
            "included": [True, True, False],
        }
    )

    filtered = label_rule_lifecycles(frame, windows)
    unfiltered = label_rule_lifecycles(frame)

    assert dict(zip(filtered["rule_id"], filtered["lifecycle"])) == {
        "R-edge": "fading",
        "R-hidden": "seasonal",
    }
    assert dict(zip(unfiltered["rule_id"], unfiltered["lifecycle"])) == {
        "R-edge": "seasonal",
        "R-hidden": "emerging",
    }


def test_lifecycle_with_one_included_window_is_seasonal():
    frame = make_lifecycle_frame({"R-one": [True]})

    labeled = label_rule_lifecycles(frame)

    assert labeled.iloc[0]["lifecycle"] == "seasonal"


def test_lifecycle_empty_frame_gets_lifecycle_column():
    frame = pd.DataFrame(
        {
            "rule_id": pd.Series(dtype="object"),
            "W01": pd.Series(dtype="bool"),
            "W02": pd.Series(dtype="bool"),
        }
    )

    labeled = label_rule_lifecycles(frame)

    assert labeled.empty
    assert "lifecycle" in labeled.columns
    assert labeled["lifecycle"].dtype == object


def test_lifecycle_validation():
    frame = make_lifecycle_frame({"R": [True, False, True]})
    windows = pd.DataFrame(
        {
            "window": ["W01", "W02", "W03"],
            "included": [True, True, True],
        }
    )

    with pytest.raises(ValueError, match="DataFrame"):
        label_rule_lifecycles("not a dataframe")

    with pytest.raises(ValueError, match="rule_id"):
        label_rule_lifecycles(frame.drop(columns=["rule_id"]))

    for ratio in (0, 1.1, True, "0.5"):
        with pytest.raises(ValueError, match="stable_ratio"):
            label_rule_lifecycles(frame, stable_ratio=ratio)

    with pytest.raises(ValueError, match="included"):
        label_rule_lifecycles(frame, windows.drop(columns=["included"]))

    with pytest.raises(ValueError, match="boolean"):
        label_rule_lifecycles(
            frame,
            pd.DataFrame(
                {
                    "window": ["W01", "W02", "W03"],
                    "included": [1, 1, 0],
                }
            ),
        )

    non_boolean = frame.copy()
    non_boolean["W01"] = non_boolean["W01"].astype(int)
    with pytest.raises(ValueError, match="boolean"):
        label_rule_lifecycles(non_boolean)

    with pytest.raises(ValueError, match="W04"):
        label_rule_lifecycles(
            frame,
            pd.DataFrame(
                {
                    "window": ["W01", "W02", "W03", "W04"],
                    "included": [True, True, True, True],
                }
            ),
        )

    with pytest.raises(ValueError, match="no included"):
        label_rule_lifecycles(
            frame,
            pd.DataFrame(
                {
                    "window": ["W01", "W02", "W03"],
                    "included": [False, False, False],
                }
            ),
        )


def test_lifecycle_input_is_not_mutated():
    frame = make_lifecycle_frame({"R": [True, False, True]})
    original = frame.copy(deep=True)

    label_rule_lifecycles(frame)
    pd.testing.assert_frame_equal(frame, original)

    frame["lifecycle"] = "stale"
    before_second_call = frame.copy(deep=True)
    labeled = label_rule_lifecycles(frame)

    pd.testing.assert_frame_equal(frame, before_second_call)
    assert labeled["lifecycle"].tolist() != ["stale"]
    assert list(labeled.columns)[-1] == "lifecycle"


def test_lifecycle_labels_on_p4_mining_output():
    transactions, windows = make_p4_rules()
    rules = mine_p4_rules(transactions, windows)
    matrix = match_rules_across_windows(rules, windows)

    labeled = label_rule_lifecycles(matrix, windows)

    assert len(labeled) == len(matrix)
    assert list(labeled.columns)[-1] == "lifecycle"
    assert get_rule_row(labeled, ["BREAD"], ["BUTTER"])["lifecycle"] == "emerging"
    assert get_rule_row(labeled, ["COFFEE"], ["CAKE"])["lifecycle"] == "seasonal"
    assert get_rule_row(labeled, ["TEA"], ["BISCUITS"])["lifecycle"] == "seasonal"
    assert set(labeled["lifecycle"]) <= set(LIFECYCLE_LABELS)


# ---------------------------------------------------------------------------
# P6: optional FP-Growth path on the same windows
# ---------------------------------------------------------------------------


def test_window_mining_supports_fpgrowth():
    transactions, windows = make_p4_rules()

    apriori_rules = mine_p4_rules(transactions, windows)
    fpgrowth_rules = mine_p4_rules(
        transactions, windows, algorithm="fpgrowth"
    )

    pd.testing.assert_frame_equal(apriori_rules, fpgrowth_rules)
    assert not fpgrowth_rules.empty
    assert list(fpgrowth_rules.columns) == list(WINDOW_RULE_COLUMNS)

    with pytest.raises(ValueError, match="algorithm"):
        mine_p4_rules(transactions, windows, algorithm="eclat")


# ---------------------------------------------------------------------------
# P7: precomputed JSON store
# ---------------------------------------------------------------------------

P7_PARAMS = {
    "min_support": 0.5,
    "min_confidence": 0.5,
    "min_lift": 1.0,
    "max_len": 3,
    "min_product_frequency": 1,
}


def make_p7_store() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Build a small P7 store from the P4 fixture."""
    transactions, windows = make_p4_rules()
    store = build_precomputed_store(
        transactions,
        windows,
        **P7_PARAMS,
        source="P4 fixture",
        generated_at="2026-12-09T00:00:00Z",
    )
    return transactions, windows, store


def test_precomputed_store_round_trip(tmp_path):
    transactions, windows, store = make_p7_store()
    path = tmp_path / "nested" / "precomputed_rules.json"

    saved = save_precomputed_store(store, path)
    assert saved == path
    assert path.is_file()
    assert precomputed_store_available(path)
    assert not precomputed_store_available(tmp_path / "missing.json")

    loaded = load_precomputed_store(path)
    assert isinstance(loaded, PrecomputedRuleStore)

    pd.testing.assert_frame_equal(loaded.windows, windows)
    expected_rules = mine_p4_rules(transactions, windows)
    pd.testing.assert_frame_equal(loaded.per_window_rules, expected_rules)

    expected_matched = label_rule_lifecycles(
        match_rules_across_windows(expected_rules, windows),
        windows,
    )
    pd.testing.assert_frame_equal(loaded.matched_rules, expected_matched)
    pd.testing.assert_frame_equal(
        load_precomputed_rules(path),
        expected_matched,
    )

    assert loaded.metadata["schema_version"] == PRECOMPUTED_SCHEMA_VERSION
    assert loaded.metadata["generated_at"] == "2026-12-09T00:00:00Z"
    assert loaded.metadata["source"] == "P4 fixture"
    assert loaded.metadata["algorithm"] == "apriori"
    assert loaded.metadata["parameters"] == {
        **P7_PARAMS,
        "algorithm": "apriori",
        "stable_ratio": DEFAULT_STABLE_RATIO,
        "date_column": "InvoiceDate",
    }
    assert loaded.metadata["counts"]["rule_window_rows"] == len(expected_rules)
    assert loaded.metadata["counts"]["unique_rules"] == len(expected_matched)
    assert loaded.metadata["counts"]["lifecycle"] == {
        label: int((expected_matched["lifecycle"] == label).sum())
        for label in LIFECYCLE_LABELS
    }
    assert "NaN" not in path.read_text(encoding="utf-8")


def test_precompute_rules_convenience_writes_and_reloads(tmp_path):
    transactions, windows = make_p4_rules()
    path = tmp_path / "precomputed_rules.json"

    loaded = precompute_rules(
        transactions,
        windows,
        path=path,
        **P7_PARAMS,
        source="P4 fixture",
        generated_at="2026-12-09T00:00:00Z",
    )

    assert isinstance(loaded, PrecomputedRuleStore)
    assert path.is_file()
    assert not loaded.per_window_rules.empty
    assert not loaded.matched_rules.empty
    assert list(loaded.matched_rules.columns)[-1] == "lifecycle"


def test_loading_precomputed_store_does_not_mine(monkeypatch, tmp_path):
    _, _, store = make_p7_store()
    path = save_precomputed_store(store, tmp_path / "precomputed_rules.json")

    def fail_mining(*args, **kwargs):
        raise AssertionError("load_precomputed_store must not mine")

    monkeypatch.setattr("src.time_compare.mine_window_rules", fail_mining)

    loaded = load_precomputed_store(path)
    assert len(loaded.matched_rules) > 0
    assert set(loaded.metadata["parameters"]) >= {"min_support", "algorithm"}


def test_missing_precomputed_store_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        load_precomputed_store(tmp_path / "missing.json")


def test_invalid_precomputed_json_raises(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")

    with pytest.raises(ValueError, match="valid JSON"):
        load_precomputed_store(path)


def test_unsupported_precomputed_schema_version_raises(tmp_path):
    _, _, store = make_p7_store()
    bad = copy.deepcopy(store)
    bad["schema_version"] = PRECOMPUTED_SCHEMA_VERSION + 1
    path = save_precomputed_store(bad, tmp_path / "rules.json")

    with pytest.raises(ValueError, match="schema_version"):
        load_precomputed_store(path)


def test_precomputed_store_requires_top_level_keys(tmp_path):
    _, _, store = make_p7_store()
    bad = copy.deepcopy(store)
    del bad["windows"]
    path = save_precomputed_store(bad, tmp_path / "rules.json")

    with pytest.raises(ValueError, match="windows"):
        load_precomputed_store(path)


def test_precomputed_store_rejects_unknown_lifecycle(tmp_path):
    _, _, store = make_p7_store()
    bad = copy.deepcopy(store)
    bad["matched_rules"][0]["lifecycle"] = "unknown"
    path = save_precomputed_store(bad, tmp_path / "rules.json")

    with pytest.raises(ValueError, match="lifecycle"):
        load_precomputed_store(path)


def test_default_precomputed_path_is_repo_data_file():
    assert Path(DEFAULT_PRECOMPUTED_PATH).name == "precomputed_rules.json"
    assert Path(DEFAULT_PRECOMPUTED_PATH).parent.name == "data"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
