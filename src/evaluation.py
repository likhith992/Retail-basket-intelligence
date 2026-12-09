"""
Time-split holdout for hit-rate evaluation (K5).

Splits cleaned retail transactions into a training period (earlier) and a
test period (later), enforcing that no future data leaks into training.
Mines association rules on the training period only.

K5 delivers the chronological holdout. K6 adds hit-rate @ K computation;
K7 adds the popularity baseline comparison.

Owned by: Khushi K Kantaria (4JK24CS056) — Cart Recommender & Hit-Rate Evaluation

References
----------
- Contract: ``.planning/contracts/evaluation_schema.md``
- Requirement: EVAL-01 in ``.planning/REQUIREMENTS.md``
- Consumers: K6 (hit-rate @ K), K7 (baseline comparison), S6 (Evaluation tab)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.basket_matrix import build_basket_matrix
from src.mining import (
    DEFAULT_MAX_LEN,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MIN_LIFT,
    DEFAULT_MIN_SUPPORT,
    empty_rules_frame,
    mine_rules,
    rules_to_records,
    validate_thresholds,
)
from src.recommender import validate_rules


@dataclass
class TimeSplit:
    """Result of a chronological train/test split (K5).

    ``train`` holds transactions up to (but not including) the cutoff;
    ``test`` holds transactions from the cutoff onwards. By construction
    every train timestamp is strictly earlier than every test timestamp, so
    no future information leaks into training.
    """

    train: pd.DataFrame
    test: pd.DataFrame
    cutoff: pd.Timestamp
    train_period: str
    test_period: str


@dataclass
class HoldoutResult:
    """Result of a time-split holdout with rules mined on training data (K5)."""

    split: TimeSplit
    rules: pd.DataFrame
    records: list[dict[str, Any]]


def split_train_test(
    df: pd.DataFrame,
    *,
    train_fraction: float = 0.7,
    date_column: str = "InvoiceDate",
    invoice_column: str = "InvoiceNo",
) -> TimeSplit:
    """
    Split cleaned transactions chronologically into train and test periods.

    The cutoff point is placed at ``train_fraction`` of the date span, so
    that roughly ``train_fraction`` of the time range is used for training
    and the remainder for testing. All training timestamps are strictly
    earlier than all test timestamps; there is no overlap and no future
    leakage into training.

    Parameters
    ----------
    df : pandas.DataFrame
        Cleaned transactions. Must contain ``date_column`` and
        ``invoice_column``. The input is never mutated.
    train_fraction : float, optional
        Fraction of the date range allocated to training, by default 0.7.
        Must satisfy ``0 < train_fraction < 1``.
    date_column : str, optional
        Timestamp column, by default ``"InvoiceDate"``.
    invoice_column : str, optional
        Basket identifier column, by default ``"InvoiceNo"``.

    Returns
    -------
    TimeSplit
        ``train`` and ``test`` DataFrames plus the cutoff timestamp and
        human-readable period strings.

    Raises
    ------
    ValueError
        If ``df`` is not a DataFrame, is empty, is missing required columns,
        contains missing/unparseable dates or missing invoice IDs,
        ``train_fraction`` is invalid, or the date range is too short to
        produce non-empty train and test periods.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("df must be a pandas DataFrame")
    if df.empty:
        raise ValueError("df must contain at least one transaction")
    _require_columns(df, [date_column, invoice_column], "transactions")

    if isinstance(train_fraction, bool) or not isinstance(
        train_fraction, (int, float)
    ):
        raise ValueError("train_fraction must be a number between 0 and 1")
    train_fraction = float(train_fraction)
    if not (0.0 < train_fraction < 1.0):
        raise ValueError("train_fraction must be between 0 and 1 (exclusive)")

    if df[invoice_column].isna().any():
        raise ValueError(f"{invoice_column} must not contain missing values")

    dates = pd.to_datetime(df[date_column], errors="coerce")
    missing = int(dates.isna().sum())
    if missing:
        raise ValueError(
            f"{date_column} contains {missing} missing or unparseable date(s)"
        )
    if getattr(dates.dtype, "tz", None) is not None:
        dates = dates.dt.tz_convert(None)
    dates = dates.astype("datetime64[ns]")

    start = dates.min()
    end = dates.max()
    if start == end:
        raise ValueError(
            "date range must span more than one instant to split"
        )

    cutoff = start + (end - start) * train_fraction

    train_mask = dates < cutoff
    test_mask = dates >= cutoff

    train_dates = dates.loc[train_mask].reset_index(drop=True)
    test_dates = dates.loc[test_mask].reset_index(drop=True)

    train = df.loc[train_mask].copy().reset_index(drop=True)
    test = df.loc[test_mask].copy().reset_index(drop=True)

    if train.empty:
        raise ValueError(
            "train_fraction is too high: training period would be empty"
        )
    if test.empty:
        raise ValueError(
            "train_fraction is too low: test period would be empty"
        )

    # Contract guarantee: no future leakage into training.
    if train_dates.max() >= test_dates.min():
        raise ValueError(
            "internal error: training and test periods overlap (leakage)"
        )

    train_period = (
        f"{_period_label(train_dates.min())} "
        f"to {_period_label(train_dates.max())}"
    )
    test_period = (
        f"{_period_label(test_dates.min())} "
        f"to {_period_label(test_dates.max())}"
    )

    return TimeSplit(
        train=train,
        test=test,
        cutoff=cutoff,
        train_period=train_period,
        test_period=test_period,
    )


def _require_columns(df: pd.DataFrame, columns: list[str], label: str) -> None:
    """Raise ``ValueError`` if any required column is missing."""
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(
            f"{label} is missing required column(s): {', '.join(missing)}"
        )


def _period_label(value: pd.Timestamp) -> str:
    """Return a compact ISO-style label for a timestamp."""
    return str(value.date())


def mine_holdout_rules(
    train_df: pd.DataFrame,
    *,
    min_support: float = DEFAULT_MIN_SUPPORT,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_lift: float = DEFAULT_MIN_LIFT,
    max_len: int | None = DEFAULT_MAX_LEN,
    min_product_frequency: int = 5,
    algorithm: str = "apriori",
) -> pd.DataFrame:
    """
    Mine association rules on the training period only (K5).

    Builds a basket matrix from ``train_df`` and runs Apriori (or FP-Growth
    via P6) on it. Because only training data is used, no future information
    leaks into the rules.

    Parameters
    ----------
    train_df : pandas.DataFrame
        Cleaned training transactions (output of :func:`split_train_test`).
    min_support : float, optional
        Minimum itemset support within the training baskets, by default
        :data:`src.mining.DEFAULT_MIN_SUPPORT`.
    min_confidence : float, optional
        Minimum rule confidence, by default
        :data:`src.mining.DEFAULT_MIN_CONFIDENCE`.
    min_lift : float, optional
        Minimum rule lift, by default :data:`src.mining.DEFAULT_MIN_LIFT`.
    max_len : int or None, optional
        Maximum itemset length, by default
        :data:`src.mining.DEFAULT_MAX_LEN`.
    min_product_frequency : int, optional
        Minimum number of baskets a product must appear in within the
        training data, by default 5.
    algorithm : {"apriori", "fpgrowth"}, optional
        Frequent-itemset miner, by default ``"apriori"``. Use
        ``"fpgrowth"`` for the optional P6 comparison.

    Returns
    -------
    pandas.DataFrame
        Rules with columns rule_id, antecedent, consequent, support,
        confidence, lift (empty when no rule meets the thresholds).

    Raises
    ------
    ValueError
        If ``train_df`` is invalid, thresholds are invalid, or the
        algorithm is unknown.
    """
    if not isinstance(train_df, pd.DataFrame):
        raise ValueError("train_df must be a pandas DataFrame")
    if train_df.empty:
        raise ValueError("train_df must contain at least one transaction")
    _require_columns(train_df, ["InvoiceNo", "StockCode"], "train transactions")

    validate_thresholds(
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        max_len=max_len,
    )
    if algorithm not in ("apriori", "fpgrowth"):
        raise ValueError("algorithm must be 'apriori' or 'fpgrowth'")

    matrix, _, _ = build_basket_matrix(
        train_df, min_product_frequency=min_product_frequency
    )
    if matrix.shape[1] == 0:
        return empty_rules_frame()

    rules = mine_rules(
        matrix,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        max_len=max_len,
        algorithm=algorithm,
    )
    return rules


def build_holdout(
    df: pd.DataFrame,
    *,
    train_fraction: float = 0.7,
    min_support: float = DEFAULT_MIN_SUPPORT,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_lift: float = DEFAULT_MIN_LIFT,
    max_len: int | None = DEFAULT_MAX_LEN,
    min_product_frequency: int = 5,
    algorithm: str = "apriori",
    date_column: str = "InvoiceDate",
    invoice_column: str = "InvoiceNo",
) -> HoldoutResult:
    """
    Build a complete time-split holdout with rules mined on training data (K5).

    Splits ``df`` chronologically, then mines association rules on the
    training period only. The result feeds K6 (hit-rate @ K) and K7
    (baseline comparison).

    Parameters
    ----------
    df : pandas.DataFrame
        Cleaned transactions with ``InvoiceNo``, ``StockCode`` and
        ``date_column``.
    train_fraction : float, optional
        Fraction of the date range allocated to training, by default 0.7.
    min_support, min_confidence, min_lift, max_len, min_product_frequency
        Mining thresholds for the training period.
    algorithm : {"apriori", "fpgrowth"}, optional
        Frequent-itemset miner, by default ``"apriori"``.
    date_column : str, optional
        Timestamp column, by default ``"InvoiceDate"``.
    invoice_column : str, optional
        Basket identifier column, by default ``"InvoiceNo"``.

    Returns
    -------
    HoldoutResult
        The train/test split, the rules mined on training data, and the
        rule records ready for :func:`src.recommender.recommend`.

    Raises
    ------
    ValueError
        If any input is invalid or the split/degenerate data prevents a
        valid holdout.
    """
    split = split_train_test(
        df,
        train_fraction=train_fraction,
        date_column=date_column,
        invoice_column=invoice_column,
    )
    rules = mine_holdout_rules(
        split.train,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        max_len=max_len,
        min_product_frequency=min_product_frequency,
        algorithm=algorithm,
    )
    records = rules_to_records(rules) if not rules.empty else []
    if records:
        validate_rules(records)

    return HoldoutResult(
        split=split,
        rules=rules,
        records=records,
    )


__all__ = [
    "TimeSplit",
    "HoldoutResult",
    "split_train_test",
    "mine_holdout_rules",
    "build_holdout",
]
