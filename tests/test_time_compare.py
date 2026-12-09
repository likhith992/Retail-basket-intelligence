"""
Unit tests for equal-length time-window construction (P3).

These tests use synthetic transactions only, so they do not depend on the UCI
data file. The real-data smoke run is done separately after implementation.
"""

import pandas as pd
import pytest

from src.time_compare import (
    DEFAULT_MIN_BASKETS,
    DEFAULT_N_WINDOWS,
    WINDOW_COLUMNS,
    assign_windows,
    make_time_windows,
    split_windows,
)


def make_transactions(dates, invoices=None) -> pd.DataFrame:
    """Build a minimal cleaned-transaction frame."""
    dates = pd.to_datetime(dates)
    if invoices is None:
        invoices = [f"INV{index:03d}" for index in range(len(dates))]
    return pd.DataFrame({"InvoiceNo": invoices, "InvoiceDate": dates})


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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
