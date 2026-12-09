"""
Time-Window Construction for Time-Aware Rule Mining
===================================================

P3: split a cleaned transaction table into equal-duration, half-open time
windows and flag windows that contain too few baskets.

The window table produced here is the input contract for P4 (mine Apriori per
window), P5 (rule lifecycle labels), P7 (precomputed store) and the Time
Compare tab (S4).

Owned by: Pragathi M Prabhu (4JK24CS082) — Association Rule Mining & Time Analysis

References
----------
- PR plan: ``.planning/PR-PLAN.md`` (P3)
- Requirement: MINING-02 in ``.planning/REQUIREMENTS.md``
- Rules produced per window: ``src/mining.py`` / ``docs/rule_schema.md``
"""

from __future__ import annotations

from typing import Any, TypedDict

import pandas as pd


#: Number of equal-duration windows used by default (roughly monthly on UCI).
DEFAULT_N_WINDOWS: int = 12

#: A window with fewer unique invoices than this is flagged, not dropped.
DEFAULT_MIN_BASKETS: int = 50

#: Columns of the window table returned by :func:`make_time_windows`.
WINDOW_COLUMNS: tuple[str, ...] = (
    "window",
    "start",
    "end",
    "basket_count",
    "included",
    "reason",
)


class TimeWindow(TypedDict):
    """One row of the window table in record form."""

    window: str
    start: pd.Timestamp
    end: pd.Timestamp
    basket_count: int
    included: bool
    reason: str


def _require_columns(df: pd.DataFrame, columns: list[str], label: str) -> None:
    """Raise ``ValueError`` if any required column is missing."""
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing required column(s): {', '.join(missing)}")


def _validate_int(value: Any, field: str, minimum: int) -> int:
    """Return ``value`` as an int ``>= minimum`` or raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _parse_dates(df: pd.DataFrame, date_column: str) -> pd.Series:
    """Parse ``date_column`` to timestamps, rejecting missing/unparseable values."""
    dates = pd.to_datetime(df[date_column], errors="coerce")
    missing = int(dates.isna().sum())
    if missing:
        raise ValueError(
            f"{date_column} contains {missing} missing or unparseable date(s)"
        )

    # Normalize to nanosecond resolution so the half-open end boundary
    # (max + 1 ns) is not rounded away on microsecond-resolution input.
    if getattr(dates.dtype, "tz", None) is not None:
        dates = dates.dt.tz_convert(None)
    return dates.astype("datetime64[ns]")


def _window_labels(n_windows: int) -> list[str]:
    """Return ``W01``, ``W02``, ... padded to a stable width."""
    width = max(2, len(str(n_windows)))
    return [f"W{index:0{width}d}" for index in range(1, n_windows + 1)]


def make_time_windows(
    df: pd.DataFrame,
    *,
    n_windows: int = DEFAULT_N_WINDOWS,
    min_baskets: int = DEFAULT_MIN_BASKETS,
    date_column: str = "InvoiceDate",
    invoice_column: str = "InvoiceNo",
) -> pd.DataFrame:
    """
    Split the date range into equal-duration windows and count baskets.

    Windows are half-open ``[start, end)`` intervals built from the first
    timestamp to one nanosecond past the last timestamp, so no transaction is
    dropped and no boundary transaction is counted twice. Every timestamp is
    covered; the last window includes the final transaction.

    A basket is one unique ``InvoiceNo``. Windows with fewer than
    ``min_baskets`` baskets are kept but marked ``included = False`` with
    ``reason = "undersized"``, so P4 and the UI can skip them explicitly
    instead of silently losing data.

    Parameters
    ----------
    df : pandas.DataFrame
        Cleaned transactions. Must contain ``date_column`` and
        ``invoice_column``. The input is never mutated.
    n_windows : int, optional
        Number of equal-duration windows, by default
        :data:`DEFAULT_N_WINDOWS`. Must be an integer ``>= 2``.
    min_baskets : int, optional
        Minimum unique invoices per window, by default
        :data:`DEFAULT_MIN_BASKETS`. Must be an integer ``>= 1``.
    date_column : str, optional
        Timestamp column, by default ``"InvoiceDate"``.
    invoice_column : str, optional
        Basket identifier column, by default ``"InvoiceNo"``.

    Returns
    -------
    pandas.DataFrame
        One row per window with columns :data:`WINDOW_COLUMNS`:
        ``window`` (str), ``start`` (inclusive), ``end`` (exclusive),
        ``basket_count`` (unique invoices), ``included`` (bool) and
        ``reason`` (``""`` or ``"undersized"``).

    Raises
    ------
    ValueError
        If ``df`` is not a DataFrame, is empty, is missing a required column,
        contains missing/unparseable dates or missing invoice IDs, a parameter
        is invalid, or the date range is too short for the requested number of
        distinct windows.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("df must be a pandas DataFrame")
    if df.empty:
        raise ValueError("df must contain at least one transaction")

    _require_columns(df, [date_column, invoice_column], "transactions")
    _validate_int(n_windows, "n_windows", 2)
    _validate_int(min_baskets, "min_baskets", 1)

    if df[invoice_column].isna().any():
        raise ValueError(f"{invoice_column} must not contain missing values")

    dates = _parse_dates(df, date_column)

    start = dates.min()
    end_exclusive = dates.max() + pd.Timedelta(nanoseconds=1)
    span_ns = int((end_exclusive - start).value)
    if span_ns < n_windows:
        raise ValueError(
            "date range is too short for n_windows equal-length windows"
        )

    # Build the edges explicitly so the final edge is exactly
    # ``max + 1 ns`` (pd.date_range(periods=...) drops the remainder and can
    # leave the last transaction outside the final window).
    edges = pd.DatetimeIndex(
        [
            start + pd.Timedelta(nanoseconds=(span_ns * index) // n_windows)
            for index in range(n_windows + 1)
        ]
    )
    if not edges.is_unique:
        raise ValueError(
            "date range is too short for n_windows equal-length windows"
        )

    labels = _window_labels(n_windows)
    assignments = pd.cut(
        dates,
        bins=edges,
        labels=labels,
        right=False,
    )
    counts = df[invoice_column].groupby(assignments, observed=False).nunique()
    basket_counts = [int(counts.get(label, 0)) for label in labels]

    windows = pd.DataFrame(
        {
            "window": labels,
            "start": edges[:-1],
            "end": edges[1:],
            "basket_count": basket_counts,
        }
    )
    windows["included"] = windows["basket_count"] >= min_baskets
    windows["reason"] = [
        "" if included else "undersized" for included in windows["included"]
    ]

    return windows.loc[:, list(WINDOW_COLUMNS)].reset_index(drop=True)


def _validate_windows_frame(windows: pd.DataFrame) -> tuple[pd.Series, pd.Series, list[str]]:
    """Validate windows created by :func:`make_time_windows`."""
    if not isinstance(windows, pd.DataFrame):
        raise ValueError("windows must be a pandas DataFrame")
    if windows.empty:
        raise ValueError("windows must contain at least one window")

    _require_columns(windows, ["window", "start", "end"], "windows")

    labels = windows["window"].tolist()
    if any(not isinstance(label, str) or label == "" for label in labels):
        raise ValueError("windows.window must contain non-empty strings")
    if windows["window"].duplicated().any():
        raise ValueError("windows.window must be unique")

    start = pd.to_datetime(windows["start"], errors="coerce").reset_index(drop=True)
    end = pd.to_datetime(windows["end"], errors="coerce").reset_index(drop=True)
    if start.isna().any() or end.isna().any():
        raise ValueError("windows.start and windows.end must be valid timestamps")

    # Match the nanosecond, timezone-naive form used by _parse_dates().
    if getattr(start.dtype, "tz", None) is not None:
        start = start.dt.tz_convert(None)
    if getattr(end.dtype, "tz", None) is not None:
        end = end.dt.tz_convert(None)
    start = start.astype("datetime64[ns]")
    end = end.astype("datetime64[ns]")

    if (start >= end).any():
        raise ValueError("every window must satisfy start < end")
    if not start.is_monotonic_increasing:
        raise ValueError("windows must be sorted by start time")

    for index in range(1, len(windows)):
        if start.iloc[index] != end.iloc[index - 1]:
            raise ValueError("windows must be contiguous (start == previous end)")

    return start, end, labels


def assign_windows(
    df: pd.DataFrame,
    windows: pd.DataFrame,
    *,
    date_column: str = "InvoiceDate",
) -> pd.DataFrame:
    """
    Add a ``window`` label to every transaction.

    Parameters
    ----------
    df : pandas.DataFrame
        Transactions with a timestamp column.
    windows : pandas.DataFrame
        Full, contiguous window table from :func:`make_time_windows`.
    date_column : str, optional
        Timestamp column, by default ``"InvoiceDate"``.

    Returns
    -------
    pandas.DataFrame
        A copy of ``df`` with an added ``window`` column (``object`` dtype).

    Raises
    ------
    ValueError
        If the window table is invalid, a date is invalid, or a transaction
        falls outside the window range.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("df must be a pandas DataFrame")
    if df.empty:
        raise ValueError("df must contain at least one transaction")

    _require_columns(df, [date_column], "transactions")
    start, end, labels = _validate_windows_frame(windows)
    dates = _parse_dates(df, date_column)

    bins = list(start) + [end.iloc[-1]]
    assigned = pd.cut(dates, bins=bins, labels=labels, right=False)
    if assigned.isna().any():
        raise ValueError("transactions contain dates outside the window range")

    result = df.copy()
    result["window"] = assigned.astype("object")
    return result


def split_windows(
    df: pd.DataFrame,
    windows: pd.DataFrame,
    *,
    date_column: str = "InvoiceDate",
) -> dict[str, pd.DataFrame]:
    """
    Split transactions into the included windows.

    Excluded (undersized) windows are skipped, matching the P3 rule that P4
    must not mine a window whose basket count is too low.

    Parameters
    ----------
    df : pandas.DataFrame
        Transactions with a timestamp column.
    windows : pandas.DataFrame
        Window table from :func:`make_time_windows`; must contain ``included``.
    date_column : str, optional
        Timestamp column, by default ``"InvoiceDate"``.

    Returns
    -------
    dict[str, pandas.DataFrame]
        ``{window_label: transactions}`` for included windows only. The
        dictionary is empty when no window is included.

    Raises
    ------
    ValueError
        If the window table lacks ``included`` or :func:`assign_windows`
        raises.
    """
    _require_columns(windows, ["included"], "windows")
    assigned = assign_windows(df, windows, date_column=date_column)
    included_labels = windows.loc[
        windows["included"].astype(bool), "window"
    ].tolist()

    return {
        label: assigned.loc[assigned["window"] == label].copy()
        for label in included_labels
    }


__all__ = [
    "DEFAULT_MIN_BASKETS",
    "DEFAULT_N_WINDOWS",
    "WINDOW_COLUMNS",
    "TimeWindow",
    "assign_windows",
    "make_time_windows",
    "split_windows",
]
