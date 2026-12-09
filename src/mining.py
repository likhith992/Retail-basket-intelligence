"""
Association Rule Mining
=======================

Rule contract, shared helpers and frequent-itemset mining. The rules produced
here feed the Rules tab (S3), the time-aware comparison (P3–P5), the
recommender (K2–K4) and the hit-rate evaluation (K5–K7).

P1 fixed the rule output schema, the rule identity scheme and the mlxtend
call contract. P2 implements static Apriori mining in :func:`mine_rules`.
P6 adds optional FP-Growth mining through the same contract.

Owned by: Pragathi M Prabhu (4JK24CS082) — Association Rule Mining & Time Analysis

References
----------
- Full schema and mlxtend API study: ``docs/rule_schema.md``
- FP-Growth benchmark: ``docs/fp_growth_comparison.md``
- Planning contract stub: ``.planning/contracts/rule_schema.md``
- Consumer contract: ``docs/recommender_contract.md``
- Requirement: MINING-01 in ``.planning/REQUIREMENTS.md``
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable as IterableABC
from typing import Any, Iterable, TypedDict

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth


#: Columns every static rule DataFrame must provide, in this order.
REQUIRED_RULE_COLUMNS: tuple[str, ...] = (
    "rule_id",
    "antecedent",
    "consequent",
    "support",
    "confidence",
    "lift",
)

#: Defaults are deliberately conservative so a full UCI run fits in 8 GB RAM.
#: Minimum support is the dominant cost driver for Apriori on a
#: 19,944 × 3,476 basket matrix; 0.02 keeps the candidate explosion in check.
DEFAULT_MIN_SUPPORT: float = 0.02
DEFAULT_MIN_CONFIDENCE: float = 0.5
DEFAULT_MIN_LIFT: float = 1.0
DEFAULT_MAX_LEN: int | None = 3

#: Frequent-itemset miners accepted by :func:`mine_rules`.
MINING_ALGORITHMS: tuple[str, ...] = ("apriori", "fpgrowth")

#: Rule IDs are direction-sensitive hashes of the canonical rule text.
RULE_ID_PREFIX: str = "R-"
RULE_ID_HEX_LENGTH: int = 12

_ITEM_SEPARATOR: str = "\x1f"
_SIDE_SEPARATOR: str = "=>"


class RuleRecord(TypedDict):
    """One association rule in the record form consumed by ``recommend()``."""

    rule_id: str
    antecedent: list[str]
    consequent: list[str]
    support: float
    confidence: float
    lift: float


def _as_non_empty_str(value: Any, field: str) -> str:
    """Return ``value`` as a non-empty string or raise ``ValueError``."""
    if not isinstance(value, str) or value == "":
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _as_probability(value: Any, field: str) -> float:
    """Return ``value`` as a finite float in ``(0, 1]`` or raise ``ValueError``."""
    number = _as_finite_float(value, field)
    if not 0.0 < number <= 1.0:
        raise ValueError(f"{field} must be greater than 0 and at most 1")
    return number


def _as_finite_float(value: Any, field: str) -> float:
    """Return ``value`` as a finite float or raise ``ValueError``."""
    if isinstance(value, (bool, str, bytes)):
        raise ValueError(f"{field} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    return number


def canonicalize_itemset(items: Iterable[str]) -> list[str]:
    """
    Normalize one side of a rule (antecedent or consequent).

    Items are validated as non-empty StockCode strings, de-duplicated and
    sorted. Sorting makes the rule text — and therefore the rule ID —
    independent of set iteration order, which is what lets P4 match the same
    rule across time windows.

    Parameters
    ----------
    items : Iterable[str]
        StockCodes from a rule side, for example a ``frozenset`` returned by
        mlxtend or a plain list.

    Returns
    -------
    list[str]
        Sorted, de-duplicated StockCodes.

    Raises
    ------
    ValueError
        If ``items`` is a bare string / bytes, is not iterable, is empty, or
        contains a non-string / empty item.
    """
    if isinstance(items, (str, bytes)) or not isinstance(items, IterableABC):
        raise ValueError(
            "itemset must be an iterable of StockCode strings, not a single string"
        )

    canonical: set[str] = set()
    for index, item in enumerate(items):
        canonical.add(_as_non_empty_str(item, f"itemset[{index}]"))

    if not canonical:
        raise ValueError("itemset must contain at least one item")

    return sorted(canonical)


def make_rule_id(antecedent: Iterable[str], consequent: Iterable[str]) -> str:
    """
    Build the stable, direction-sensitive ID for a rule.

    The ID is ``"R-"`` plus the first 12 hex characters of
    ``sha1(canonical_antecedent + "=>" + canonical_consequent)``. Both sides
    are canonicalized first, so ``{"A", "B"} -> {"C"}`` always gets the same
    ID regardless of input order. Direction matters: ``A -> B`` and ``B -> A``
    are different rules and get different IDs.

    Parameters
    ----------
    antecedent : Iterable[str]
        Trigger StockCodes.
    consequent : Iterable[str]
        Suggested StockCodes.

    Returns
    -------
    str
        Rule ID such as ``"R-e09743758a61"``.

    Raises
    ------
    ValueError
        If either side is invalid (see :func:`canonicalize_itemset`).
    """
    left = canonicalize_itemset(antecedent)
    right = canonicalize_itemset(consequent)
    payload = _ITEM_SEPARATOR.join(left) + _SIDE_SEPARATOR + _ITEM_SEPARATOR.join(right)
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()
    return RULE_ID_PREFIX + digest[:RULE_ID_HEX_LENGTH]


def empty_rules_frame() -> pd.DataFrame:
    """
    Return an empty rule DataFrame with the contract columns and dtypes.

    This is the required result when mining finds no rules; callers can keep
    one code path instead of special-casing ``None``.

    Returns
    -------
    pandas.DataFrame
        Columns ``rule_id``, ``antecedent``, ``consequent``, ``support``,
        ``confidence``, ``lift`` with zero rows.
    """
    return pd.DataFrame(
        {
            "rule_id": pd.Series(dtype="object"),
            "antecedent": pd.Series(dtype="object"),
            "consequent": pd.Series(dtype="object"),
            "support": pd.Series(dtype="float64"),
            "confidence": pd.Series(dtype="float64"),
            "lift": pd.Series(dtype="float64"),
        }
    )


def validate_thresholds(
    min_support: float = DEFAULT_MIN_SUPPORT,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_lift: float = DEFAULT_MIN_LIFT,
    max_len: int | None = DEFAULT_MAX_LEN,
) -> None:
    """
    Validate the mining parameters shared by P2 (static) and P4 (per window).

    Parameters
    ----------
    min_support : float, optional
        Minimum itemset support, ``0 < min_support <= 1``.
    min_confidence : float, optional
        Minimum rule confidence, ``0 < min_confidence <= 1``.
    min_lift : float, optional
        Minimum rule lift, ``min_lift >= 0``.
    max_len : int or None, optional
        Maximum itemset length. ``None`` means no cap; otherwise it must be an
        integer ``>= 2`` because a rule needs at least one item on each side.

    Raises
    ------
    ValueError
        If any parameter is outside its allowed range.
    """
    _as_probability(min_support, "min_support")
    _as_probability(min_confidence, "min_confidence")

    lift = _as_finite_float(min_lift, "min_lift")
    if lift < 0.0:
        raise ValueError("min_lift must be greater than or equal to 0")

    if max_len is None:
        return
    if isinstance(max_len, bool) or not isinstance(max_len, int):
        raise ValueError("max_len must be an integer or None")
    if max_len < 2:
        raise ValueError("max_len must be at least 2 (antecedent + consequent)")


def rules_to_records(rules: pd.DataFrame) -> list[dict[str, Any]]:
    """
    Convert a rule DataFrame into validated record form for ``recommend()``.

    The required columns must be present. ``antecedent`` and ``consequent``
    are re-canonicalized, so raw mlxtend ``frozenset`` values are converted to
    sorted ``list[str]``. Extra columns (for example ``window`` or
    ``lifecycle`` added in P4/P5) are preserved untouched, matching the
    recommender contract.

    Parameters
    ----------
    rules : pandas.DataFrame
        Rules from :func:`mine_rules` or from the precomputed rule store.

    Returns
    -------
    list[dict[str, Any]]
        One dictionary per rule, ready for ``recommend(cart, records)``.

    Raises
    ------
    ValueError
        If ``rules`` is not a DataFrame or a required column is missing.
    """
    if not isinstance(rules, pd.DataFrame):
        raise ValueError("rules must be a pandas DataFrame (use rules_to_records)")

    missing = [
        column for column in REQUIRED_RULE_COLUMNS if column not in rules.columns
    ]
    if missing:
        raise ValueError(f"rules is missing required column(s): {', '.join(missing)}")

    records: list[dict[str, Any]] = []
    for record in rules.to_dict("records"):
        record["antecedent"] = canonicalize_itemset(record["antecedent"])
        record["consequent"] = canonicalize_itemset(record["consequent"])
        records.append(record)
    return records


def _as_boolean_matrix(basket_matrix: pd.DataFrame) -> pd.DataFrame:
    """Return ``basket_matrix`` as a Boolean frame or raise ``ValueError``.

    L4 already returns a bool matrix. Non-bool frames are accepted only when
    every cell is 0 or 1, so a counts matrix is not silently treated as a
    basket matrix.
    """
    if basket_matrix.isna().to_numpy().any():
        raise ValueError("basket_matrix must not contain missing values")

    if all(pd.api.types.is_bool_dtype(dtype) for dtype in basket_matrix.dtypes):
        return basket_matrix

    values = set(pd.unique(basket_matrix.to_numpy().ravel()).tolist())
    if not values.issubset({0, 1}):
        raise ValueError(
            "basket_matrix must be Boolean or contain only 0/1 values"
        )

    return basket_matrix.astype(bool)


def mine_rules(
    basket_matrix: pd.DataFrame,
    *,
    min_support: float = DEFAULT_MIN_SUPPORT,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_lift: float = DEFAULT_MIN_LIFT,
    max_len: int | None = DEFAULT_MAX_LEN,
    algorithm: str = "apriori",
) -> pd.DataFrame:
    """
    Mine association rules from a Boolean invoice × product matrix.

    The output contract is fixed by ``docs/rule_schema.md``. The function
    consumes the matrix built by
    :func:`src.basket_matrix.build_basket_matrix` — one Boolean row per
    invoice, one Boolean column per StockCode — generates frequent itemsets
    with Apriori (default) or FP-Growth, and returns
    support/confidence/lift per rule, sorted by ``lift``, ``confidence``,
    ``support`` and ``rule_id`` (all descending except the ID).

    Parameters
    ----------
    basket_matrix : pandas.DataFrame
        Boolean basket matrix (bool or 0/1 values). The ``InvoiceNo`` index is
        ignored; column names are the product keys. The input is never
        mutated.
    min_support : float, optional
        Minimum itemset support, by default :data:`DEFAULT_MIN_SUPPORT`.
    min_confidence : float, optional
        Minimum rule confidence, by default :data:`DEFAULT_MIN_CONFIDENCE`.
    min_lift : float, optional
        Minimum rule lift, by default :data:`DEFAULT_MIN_LIFT`.
    max_len : int or None, optional
        Maximum itemset length, by default :data:`DEFAULT_MAX_LEN`.
    algorithm : {"apriori", "fpgrowth"}, optional
        Frequent-itemset miner, by default ``"apriori"``. FP-Growth is the
        optional P6 comparison path; both algorithms produce the same rule
        contract for the same thresholds.

    Returns
    -------
    pandas.DataFrame
        Exactly :data:`REQUIRED_RULE_COLUMNS`; an empty frame with those
        columns when no rule passes the thresholds.

    Raises
    ------
    ValueError
        If ``basket_matrix`` is not a DataFrame, contains missing or
        non-binary values, a threshold is invalid, or ``algorithm`` is not
        one of :data:`MINING_ALGORITHMS`.
    """
    if not isinstance(basket_matrix, pd.DataFrame):
        raise ValueError("basket_matrix must be a pandas DataFrame")

    if not isinstance(algorithm, str) or algorithm not in MINING_ALGORITHMS:
        raise ValueError("algorithm must be 'apriori' or 'fpgrowth'")

    validate_thresholds(
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        max_len=max_len,
    )

    if basket_matrix.shape[0] == 0 or basket_matrix.shape[1] == 0:
        return empty_rules_frame()

    matrix = _as_boolean_matrix(basket_matrix)

    if algorithm == "apriori":
        frequent_itemsets = apriori(
            matrix,
            min_support=min_support,
            use_colnames=True,
            max_len=max_len,
            low_memory=True,
        )
    else:
        frequent_itemsets = fpgrowth(
            matrix,
            min_support=min_support,
            use_colnames=True,
            max_len=max_len,
        )
    if frequent_itemsets.empty:
        return empty_rules_frame()

    mined = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=min_confidence,
    )
    if mined.empty:
        return empty_rules_frame()

    mined = mined[mined["lift"] >= min_lift]
    if mined.empty:
        return empty_rules_frame()

    records: list[dict[str, Any]] = []
    for rule in mined.itertuples(index=False):
        antecedent = canonicalize_itemset(rule.antecedents)
        consequent = canonicalize_itemset(rule.consequents)
        records.append(
            {
                "rule_id": make_rule_id(antecedent, consequent),
                "antecedent": antecedent,
                "consequent": consequent,
                "support": float(rule.support),
                "confidence": float(rule.confidence),
                "lift": float(rule.lift),
            }
        )

    rules = pd.DataFrame.from_records(records, columns=list(REQUIRED_RULE_COLUMNS))
    rules = rules.drop_duplicates(subset="rule_id", keep="first")
    rules = rules.sort_values(
        ["lift", "confidence", "support", "rule_id"],
        ascending=[False, False, False, True],
        kind="mergesort",
    )
    return rules.loc[:, list(REQUIRED_RULE_COLUMNS)].reset_index(drop=True)


def mine_rules_fpgrowth(
    basket_matrix: pd.DataFrame,
    *,
    min_support: float = DEFAULT_MIN_SUPPORT,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_lift: float = DEFAULT_MIN_LIFT,
    max_len: int | None = DEFAULT_MAX_LEN,
) -> pd.DataFrame:
    """
    Mine association rules with FP-Growth.

    This is the optional P6 comparison path. It has the same parameters,
    validation, output columns and ordering as :func:`mine_rules`; only the
    frequent-itemset miner changes. Apriori remains the default.

    See Also
    --------
    mine_rules : Shared implementation and full parameter documentation.
    """
    return mine_rules(
        basket_matrix,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        max_len=max_len,
        algorithm="fpgrowth",
    )


__all__ = [
    "DEFAULT_MAX_LEN",
    "DEFAULT_MIN_CONFIDENCE",
    "DEFAULT_MIN_LIFT",
    "DEFAULT_MIN_SUPPORT",
    "MINING_ALGORITHMS",
    "REQUIRED_RULE_COLUMNS",
    "RULE_ID_HEX_LENGTH",
    "RULE_ID_PREFIX",
    "RuleRecord",
    "canonicalize_itemset",
    "empty_rules_frame",
    "make_rule_id",
    "mine_rules",
    "mine_rules_fpgrowth",
    "rules_to_records",
    "validate_thresholds",
]
