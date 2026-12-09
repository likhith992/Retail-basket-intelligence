"""
Time-Window Construction for Time-Aware Rule Mining
===================================================

P3: split a cleaned transaction table into equal-duration, half-open time
windows and flag windows that contain too few baskets.

P4: mine Apriori independently inside each included window and match the
resulting rules across windows by their stable antecedent+consequent hash.

P5: label each matched rule as stable, emerging, fading or seasonal from its
presence across the included windows.

P6 adds an optional ``algorithm="fpgrowth"`` switch to per-window mining for
the Apriori/FP-Growth comparison.

The window and rule tables produced here feed P7 (precomputed store) and the
Time Compare tab (S4).

Owned by: Pragathi M Prabhu (4JK24CS082) — Association Rule Mining & Time Analysis

References
----------
- PR plan: ``.planning/PR-PLAN.md`` (P3, P4)
- Requirement: MINING-02 in ``.planning/REQUIREMENTS.md``
- Rules produced per window: ``src/mining.py`` / ``docs/rule_schema.md``
"""

from __future__ import annotations

import math
from typing import Any, TypedDict

import pandas as pd

from src.basket_matrix import build_basket_matrix
from src.mining import (
    DEFAULT_MAX_LEN,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MIN_LIFT,
    DEFAULT_MIN_SUPPORT,
    MINING_ALGORITHMS,
    canonicalize_itemset,
    empty_rules_frame,
    make_rule_id,
    mine_rules,
    validate_thresholds,
)


#: Number of equal-duration windows used by default (roughly monthly on UCI).
DEFAULT_N_WINDOWS: int = 12

#: A window with fewer unique invoices than this is flagged, not dropped.
DEFAULT_MIN_BASKETS: int = 50

#: Default ``min_support`` for per-window mining. The static default (0.02)
#: admits far too many itemsets in a window because each window has only a
#: fraction of the dataset's baskets; 0.025 keeps the UCI rule set manageable.
DEFAULT_WINDOW_MIN_SUPPORT: float = 0.025

#: A rule must appear in at least this fraction of included windows, including
#: the first and last, to be labelled ``stable``.
DEFAULT_STABLE_RATIO: float = 0.75

#: Allowed lifecycle labels, in report order.
LIFECYCLE_LABELS: tuple[str, ...] = (
    "stable",
    "emerging",
    "fading",
    "seasonal",
)

#: Columns of the window table returned by :func:`make_time_windows`.
WINDOW_COLUMNS: tuple[str, ...] = (
    "window",
    "start",
    "end",
    "basket_count",
    "included",
    "reason",
)

#: Columns of the long per-window rule table from :func:`mine_window_rules`.
WINDOW_RULE_COLUMNS: tuple[str, ...] = (
    "window",
    "rule_id",
    "antecedent",
    "consequent",
    "support",
    "confidence",
    "lift",
)

#: Fixed (non-window) columns of :func:`match_rules_across_windows` output.
MATCH_SUMMARY_COLUMNS: tuple[str, ...] = (
    "rule_id",
    "antecedent",
    "consequent",
    "appearances",
    "windows_present",
    "first_window",
    "last_window",
    "mean_support",
    "mean_confidence",
    "mean_lift",
    "max_lift",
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


def _empty_window_rules_frame() -> pd.DataFrame:
    """Return an empty long per-window rule frame."""
    frame = empty_rules_frame()
    frame.insert(0, "window", pd.Series(dtype="object"))
    return frame.loc[:, list(WINDOW_RULE_COLUMNS)]


def mine_window_rules(
    df: pd.DataFrame,
    windows: pd.DataFrame,
    *,
    min_support: float = DEFAULT_WINDOW_MIN_SUPPORT,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_lift: float = DEFAULT_MIN_LIFT,
    max_len: int | None = DEFAULT_MAX_LEN,
    min_product_frequency: int = 5,
    algorithm: str = "apriori",
    date_column: str = "InvoiceDate",
) -> pd.DataFrame:
    """
    Mine rules independently inside each included time window.

    Every window uses the same thresholds, so differences between windows are
    driven by the data rather than by changing parameters. Excluded
    (undersized) windows from :func:`make_time_windows` are skipped. Products
    are filtered per window with ``min_product_frequency``, matching the static
    pipeline's rare-product rule but relative to that window's baskets.

    Parameters
    ----------
    df : pandas.DataFrame
        Cleaned transactions with ``InvoiceNo``, ``StockCode`` and
        ``date_column``. The input is never mutated.
    windows : pandas.DataFrame
        Window table from :func:`make_time_windows`, including ``included``.
    min_support : float, optional
        Minimum itemset support within each window, by default
        :data:`DEFAULT_WINDOW_MIN_SUPPORT` (0.025). Passed unchanged to
        :func:`src.mining.mine_rules` for every window.
    min_confidence : float, optional
        Passed unchanged to :func:`src.mining.mine_rules`.
    min_lift : float, optional
        Passed unchanged to :func:`src.mining.mine_rules`.
    max_len : int or None, optional
        Passed unchanged to :func:`src.mining.mine_rules`.
    min_product_frequency : int, optional
        Minimum number of baskets a product must appear in within a window,
        by default 5. Must be an integer ``>= 1``.
    algorithm : {"apriori", "fpgrowth"}, optional
        Frequent-itemset miner, by default ``"apriori"``. Use ``"fpgrowth"``
        for the optional P6 comparison; both produce the same output contract.
    date_column : str, optional
        Timestamp column, by default ``"InvoiceDate"``.

    Returns
    -------
    pandas.DataFrame
        Long table with columns :data:`WINDOW_RULE_COLUMNS`: one row per rule
        per window, in included-window order. Empty (with contract columns)
        when no window produces a rule.

    Raises
    ------
    ValueError
        If the inputs are invalid, a threshold is invalid,
        ``min_product_frequency`` is invalid, or ``algorithm`` is not one of
        :data:`src.mining.MINING_ALGORITHMS`.

    Notes
    -----
    ``rule_id`` is the stable antecedent+consequent hash from P1, so the same
    rule mined in different windows carries the same ID. Use
    :func:`match_rules_across_windows` to turn this long table into a
    cross-window view.

    ``min_support`` is a fraction of each window's own baskets. A window has
    far fewer baskets than the full dataset, so the static ``0.02`` default
    admits many more itemsets: on UCI it produced ~160k rule-window rows,
    while ``0.025`` produced ~2k rows / ~1.3k unique rules. The window default
    is therefore 0.025; tune it for the P7 cache/UI budget.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("df must be a pandas DataFrame")
    if not isinstance(windows, pd.DataFrame):
        raise ValueError("windows must be a pandas DataFrame")

    _require_columns(
        df,
        ["InvoiceNo", "StockCode", date_column],
        "transactions",
    )
    _require_columns(windows, ["included"], "windows")
    validate_thresholds(
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        max_len=max_len,
    )
    if not isinstance(algorithm, str) or algorithm not in MINING_ALGORITHMS:
        raise ValueError("algorithm must be 'apriori' or 'fpgrowth'")
    _validate_int(min_product_frequency, "min_product_frequency", 1)

    window_frames = split_windows(df, windows, date_column=date_column)
    if not window_frames:
        return _empty_window_rules_frame()

    included_labels = windows.loc[
        windows["included"].astype(bool), "window"
    ].tolist()

    parts: list[pd.DataFrame] = []
    for label in included_labels:
        transactions = window_frames.get(label)
        if transactions is None or transactions.empty:
            continue

        matrix, _, _ = build_basket_matrix(
            transactions,
            min_product_frequency=min_product_frequency,
        )
        if matrix.shape[1] == 0:
            continue

        rules = mine_rules(
            matrix,
            min_support=min_support,
            min_confidence=min_confidence,
            min_lift=min_lift,
            max_len=max_len,
            algorithm=algorithm,
        )
        if rules.empty:
            continue

        rules = rules.copy()
        rules.insert(0, "window", label)
        parts.append(rules)

    if not parts:
        return _empty_window_rules_frame()

    result = pd.concat(parts, ignore_index=True)
    return result.loc[:, list(WINDOW_RULE_COLUMNS)].reset_index(drop=True)


def _empty_match_frame(labels: list[str]) -> pd.DataFrame:
    """Return an empty cross-window rule frame with window columns."""
    columns = [
        *MATCH_SUMMARY_COLUMNS[:3],
        *labels,
        *MATCH_SUMMARY_COLUMNS[3:],
    ]
    data: dict[str, pd.Series] = {}
    for column in columns:
        if column in labels:
            data[column] = pd.Series(dtype="bool")
        elif column == "appearances":
            data[column] = pd.Series(dtype="int64")
        elif column in (
            "mean_support",
            "mean_confidence",
            "mean_lift",
            "max_lift",
        ):
            data[column] = pd.Series(dtype="float64")
        else:
            data[column] = pd.Series(dtype="object")
    return pd.DataFrame(data, columns=columns)


def match_rules_across_windows(
    per_window_rules: pd.DataFrame,
    windows: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Match rules across windows by their antecedent+consequent hash.

    The rule ID is recomputed from each rule's canonical antecedent and
    consequent, so input IDs are not trusted and rules with the same content
    always land in the same row. Presence is recorded for every window in
    ``windows`` (including windows where the rule never fired), which is the
    input P5 needs to label rules as stable, emerging, fading or seasonal.

    Parameters
    ----------
    per_window_rules : pandas.DataFrame
        Long table from :func:`mine_window_rules` with columns
        ``window, rule_id, antecedent, consequent, support, confidence, lift``.
    windows : pandas.DataFrame or None, optional
        Window table from :func:`make_time_windows`. Its ``window`` order
        defines the presence columns and ``first_window``/``last_window``.
        When omitted, window labels are derived from ``per_window_rules`` and
        sorted lexicographically.

    Returns
    -------
    pandas.DataFrame
        One row per unique rule. Columns are ``rule_id``, ``antecedent``,
        ``consequent``, one Boolean column per window, then ``appearances``,
        ``windows_present``, ``first_window``, ``last_window``,
        ``mean_support``, ``mean_confidence``, ``mean_lift`` and ``max_lift``.
        Means are over windows where the rule is present. Rows are sorted by
        ``appearances`` (descending), ``mean_lift`` (descending) and
        ``rule_id`` (ascending).

    Raises
    ------
    ValueError
        If an input is not a DataFrame, a required column is missing, a
        metric is non-numeric or missing, a rule is invalid, a rule/window
        pair is duplicated, or a rule refers to a window not in ``windows``.

    Notes
    -----
    A rule that appears in a window is marked ``True`` for that window. A rule
    absent from a window is ``False``; it is not treated as a missing value.
    """
    if not isinstance(per_window_rules, pd.DataFrame):
        raise ValueError("per_window_rules must be a pandas DataFrame")

    _require_columns(
        per_window_rules,
        ["window", "rule_id", "antecedent", "consequent", "support", "confidence", "lift"],
        "per_window_rules",
    )

    if windows is not None:
        if not isinstance(windows, pd.DataFrame):
            raise ValueError("windows must be a pandas DataFrame or None")
        _require_columns(windows, ["window"], "windows")
        labels = windows["window"].tolist()
        if any(not isinstance(label, str) or label == "" for label in labels):
            raise ValueError("windows.window must contain non-empty strings")
        if len(labels) != len(set(labels)):
            raise ValueError("windows.window must be unique")
    else:
        labels = sorted(
            per_window_rules["window"].dropna().unique().tolist()
        )

    if per_window_rules.empty:
        return _empty_match_frame(labels)

    for metric in ("support", "confidence", "lift"):
        if not pd.api.types.is_numeric_dtype(per_window_rules[metric]):
            raise ValueError(f"per_window_rules.{metric} must be numeric")
        if per_window_rules[metric].isna().any():
            raise ValueError(
                f"per_window_rules.{metric} must not contain missing values"
            )

    rule_windows = per_window_rules["window"].tolist()
    if any(not isinstance(label, str) or label == "" for label in rule_windows):
        raise ValueError(
            "per_window_rules.window must contain non-empty strings"
        )
    unknown = sorted(set(rule_windows) - set(labels))
    if unknown:
        raise ValueError(
            "per_window_rules contains unknown window(s): "
            + ", ".join(unknown)
        )

    records: dict[str, dict[str, Any]] = {}
    for row in per_window_rules.itertuples(index=False):
        antecedent = canonicalize_itemset(row.antecedent)
        consequent = canonicalize_itemset(row.consequent)
        rule_id = make_rule_id(antecedent, consequent)

        entry = records.get(rule_id)
        if entry is None:
            entry = {
                "rule_id": rule_id,
                "antecedent": antecedent,
                "consequent": consequent,
                "metrics": {},
            }
            records[rule_id] = entry
        if row.window in entry["metrics"]:
            raise ValueError(
                f"duplicate rule {rule_id} in window {row.window}"
            )
        entry["metrics"][row.window] = (
            float(row.support),
            float(row.confidence),
            float(row.lift),
        )

    rows: list[dict[str, Any]] = []
    for entry in records.values():
        metrics = entry["metrics"]
        present = [label for label in labels if label in metrics]
        values = [metrics[label] for label in present]

        record: dict[str, Any] = {
            "rule_id": entry["rule_id"],
            "antecedent": entry["antecedent"],
            "consequent": entry["consequent"],
        }
        for label in labels:
            record[label] = label in metrics
        record.update(
            {
                "appearances": len(present),
                "windows_present": present,
                "first_window": present[0] if present else None,
                "last_window": present[-1] if present else None,
                "mean_support": sum(value[0] for value in values)
                / len(values),
                "mean_confidence": sum(value[1] for value in values)
                / len(values),
                "mean_lift": sum(value[2] for value in values)
                / len(values),
                "max_lift": max(value[2] for value in values),
            }
        )
        rows.append(record)

    columns = [
        *MATCH_SUMMARY_COLUMNS[:3],
        *labels,
        *MATCH_SUMMARY_COLUMNS[3:],
    ]
    result = pd.DataFrame(rows, columns=columns)
    for label in labels:
        result[label] = result[label].astype(bool)
    result["appearances"] = result["appearances"].astype("int64")
    for metric in (
        "mean_support",
        "mean_confidence",
        "mean_lift",
        "max_lift",
    ):
        result[metric] = result[metric].astype("float64")

    return result.sort_values(
        ["appearances", "mean_lift", "rule_id"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)


def label_rule_lifecycles(
    rule_windows: pd.DataFrame,
    windows: pd.DataFrame | None = None,
    *,
    stable_ratio: float = DEFAULT_STABLE_RATIO,
) -> pd.DataFrame:
    """
    Label each matched rule as stable, emerging, fading or seasonal.

    Lifecycle is decided from **presence**, not metric magnitude:

    - ``stable``: present in at least ``stable_ratio`` of the included windows,
      including both the first and the last window.
    - ``emerging``: not stable, absent in the first window and present in the
      last window.
    - ``fading``: not stable, present in the first window and absent in the
      last window.
    - ``seasonal``: every remaining pattern, including middle-only, intermittent
      and single-window rules. The label means "window-specific or irregular",
      not necessarily an annual season.

    With fewer than two included windows, every rule is labelled ``seasonal``
    because persistence cannot be measured.

    Parameters
    ----------
    rule_windows : pandas.DataFrame
        Cross-window table from :func:`match_rules_across_windows`. Must have
        ``rule_id`` and one Boolean presence column per window. Other columns
        are preserved.
    windows : pandas.DataFrame or None, optional
        Window table from :func:`make_time_windows`. When supplied, only
        windows with ``included == True`` are used, so undersized/excluded
        windows cannot make a rule look absent. When omitted, every non-summary
        column in ``rule_windows`` is treated as a window column.
    stable_ratio : float, optional
        Minimum presence fraction for ``stable``, by default
        :data:`DEFAULT_STABLE_RATIO` (0.75). Must be ``0 < stable_ratio <= 1``.

    Returns
    -------
    pandas.DataFrame
        A copy of ``rule_windows`` with a ``lifecycle`` column appended. The
        input is never mutated.

    Raises
    ------
    ValueError
        If an input is not a DataFrame, a required column is missing, a
        presence column is not Boolean, no included windows are available for
        labelling, or ``stable_ratio`` is invalid.

    Notes
    -----
    Presence is read left-to-right from the window columns. When ``windows``
    is supplied, its ``window`` order is authoritative and its excluded rows
    are ignored. Use this mode for normal pipeline output so lifecycle labels
    are comparable across runs.
    """
    if not isinstance(rule_windows, pd.DataFrame):
        raise ValueError("rule_windows must be a pandas DataFrame")

    _require_columns(rule_windows, ["rule_id"], "rule_windows")

    if isinstance(stable_ratio, bool) or not isinstance(
        stable_ratio, (int, float)
    ):
        raise ValueError("stable_ratio must be greater than 0 and at most 1")
    ratio = float(stable_ratio)
    if not 0.0 < ratio <= 1.0:
        raise ValueError("stable_ratio must be greater than 0 and at most 1")

    if windows is not None:
        if not isinstance(windows, pd.DataFrame):
            raise ValueError("windows must be a pandas DataFrame or None")
        _require_columns(windows, ["window", "included"], "windows")

        window_labels = windows["window"].tolist()
        if any(
            not isinstance(label, str) or label == ""
            for label in window_labels
        ):
            raise ValueError("windows.window must contain non-empty strings")
        if len(window_labels) != len(set(window_labels)):
            raise ValueError("windows.window must be unique")
        if not pd.api.types.is_bool_dtype(windows["included"]):
            raise ValueError("windows.included must be boolean")

        labels = windows.loc[
            windows["included"].astype(bool), "window"
        ].tolist()
    else:
        labels = [
            column
            for column in rule_windows.columns
            if column not in MATCH_SUMMARY_COLUMNS and column != "lifecycle"
        ]

    if any(not isinstance(label, str) or label == "" for label in labels):
        raise ValueError("window column names must be non-empty strings")

    if rule_windows.empty:
        result = rule_windows.drop(columns=["lifecycle"], errors="ignore").copy()
        result["lifecycle"] = pd.Series(dtype="object")
        return result

    if not labels:
        raise ValueError(
            "no included windows are available to label rule lifecycles"
        )

    _require_columns(rule_windows, labels, "rule_windows")
    for label in labels:
        if not pd.api.types.is_bool_dtype(rule_windows[label]):
            raise ValueError(f"rule_windows.{label} must be boolean")

    presence = rule_windows.loc[:, labels].to_numpy(dtype=bool, copy=False)
    appearances = presence.sum(axis=1)
    first_present = presence[:, 0]
    last_present = presence[:, -1]
    window_count = len(labels)
    stable_cutoff = math.ceil(window_count * ratio)

    lifecycle: list[str] = []
    for index in range(len(rule_windows)):
        count = int(appearances[index])
        appeared_first = bool(first_present[index])
        appeared_last = bool(last_present[index])

        if window_count < 2:
            lifecycle.append("seasonal")
        elif count >= stable_cutoff and appeared_first and appeared_last:
            lifecycle.append("stable")
        elif not appeared_first and appeared_last:
            lifecycle.append("emerging")
        elif appeared_first and not appeared_last:
            lifecycle.append("fading")
        else:
            lifecycle.append("seasonal")

    result = rule_windows.drop(columns=["lifecycle"], errors="ignore").copy()
    result["lifecycle"] = lifecycle
    return result


__all__ = [
    "DEFAULT_MIN_BASKETS",
    "DEFAULT_N_WINDOWS",
    "DEFAULT_STABLE_RATIO",
    "DEFAULT_WINDOW_MIN_SUPPORT",
    "LIFECYCLE_LABELS",
    "MATCH_SUMMARY_COLUMNS",
    "WINDOW_COLUMNS",
    "WINDOW_RULE_COLUMNS",
    "TimeWindow",
    "assign_windows",
    "label_rule_lifecycles",
    "make_time_windows",
    "match_rules_across_windows",
    "mine_window_rules",
    "split_windows",
]
