"""
Explainable Cart Recommender — K1 contract
==========================================

Contract and validation layer for the cart recommender used by the
Streamlit "Recommend" tab.

K1 defines *what* goes in and *what* comes out, and fixes the cart-matching,
ranking, explanation and fallback rules. The implementation of those rules
lands in later work packages:

- K2: antecedent matching and cart exclusion (implemented in ``match_rules``)
- K3: ranking by lift/confidence and the explanation sentence (implemented in
  ``rank_candidates``)
- K4: popularity fallback for cold start (implemented in ``recommend`` via
  ``_fallback_normalized``)

Owned by: Khushi K Kantaria (4JK24CS056) — Cart Recommender & Hit-Rate Evaluation

References
----------
- Contract document: ``docs/recommender_contract.md``
- Rule output schema (producer: Pragathi): ``.planning/contracts/rule_schema.md``
- Requirement: REC-01 in ``.planning/REQUIREMENTS.md``
"""

from __future__ import annotations

import math
from collections.abc import Iterable as IterableABC
from collections.abc import Mapping
from typing import Any, Iterable, Sequence, TypedDict


#: Default number of suggestions returned for a cart.
DEFAULT_K = 5

#: Fields every rule must provide. ``window`` and ``lifecycle`` are optional.
REQUIRED_RULE_FIELDS: tuple[str, ...] = (
    "rule_id",
    "antecedent",
    "consequent",
    "support",
    "confidence",
    "lift",
)

#: Exact plain-language explanation format (from the approved draft contract).
#:
#: ``trigger_items`` and ``consequent`` are joined product lists, and the
#: metrics are rendered with the format spec shown here. K3 fills this
#: template in; K1 only fixes the wording and the placeholders.
EXPLANATION_TEMPLATE = (
    "Because {trigger_items} are in your cart, we suggest {consequent}. "
    "Support: {support:.3f}, Confidence: {confidence:.3f}, Lift: {lift:.2f}."
)

#: Explanation used for popularity-fallback suggestions. The fallback is not
#: rule-based, so it deliberately reports no rule metrics.
_FALLBACK_EXPLANATION_TEMPLATE = "Popular item: {product}."


class Suggestion(TypedDict):
    """One ranked product suggestion returned to the UI."""

    product: str
    rank: int
    rule_id: str
    antecedent: list[str]
    consequent: list[str]
    support: float
    confidence: float
    lift: float
    explanation: str


class RecommendationResult(TypedDict):
    """Top-level output of :func:`recommend`."""

    suggestions: list[Suggestion]
    fallback_used: bool
    explanation_template: str


class MatchCandidate(TypedDict):
    """
    One raw product candidate produced by a matching rule (K2).

    This is the intermediate form consumed by K3 ranking. Unlike
    :class:`Suggestion`, it has no ``rank`` or ``explanation`` yet, and the
    same product may appear once per matching rule; K3 resolves those
    duplicates before returning the final suggestions.
    """

    product: str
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


def _as_items(value: Any, field: str) -> list[str]:
    """Normalize one side of a rule (antecedent or consequent) to ``list[str]``."""
    if isinstance(value, (str, bytes)) or not isinstance(value, IterableABC):
        raise ValueError(f"{field} must be a sequence of StockCode strings")

    items = list(value)
    if not items:
        raise ValueError(f"{field} must contain at least one item")

    return [_as_non_empty_str(item, f"{field}[{index}]") for index, item in enumerate(items)]


def _as_metric(value: Any, field: str) -> float:
    """Return ``value`` as a finite, non-negative float or raise ``ValueError``."""
    if isinstance(value, (bool, str, bytes)):
        raise ValueError(f"{field} must be a finite non-negative number")

    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be a finite non-negative number") from exc

    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field} must be a finite non-negative number")
    return number


def normalize_cart(cart_items: Sequence[str]) -> list[str]:
    """
    Validate a cart and remove duplicate StockCodes.

    Duplicates are removed while preserving the order of first appearance,
    so the result is deterministic and safe to use as a set. An empty cart is
    legal: it takes the popularity-fallback path (K4).

    Parameters
    ----------
    cart_items : Sequence[str]
        StockCodes currently in the user's cart.

    Returns
    -------
    list[str]
        The cart with duplicates removed, in first-seen order.

    Raises
    ------
    ValueError
        If ``cart_items`` is a bare string or contains a non-string / empty
        StockCode.
    """
    if isinstance(cart_items, (str, bytes)) or not isinstance(cart_items, IterableABC):
        raise ValueError("cart_items must be a sequence of StockCode strings")

    seen: set[str] = set()
    cart: list[str] = []
    for index, item in enumerate(cart_items):
        code = _as_non_empty_str(item, f"cart_items[{index}]")
        if code not in seen:
            seen.add(code)
            cart.append(code)
    return cart


def normalize_rule(rule: Mapping[str, Any]) -> dict[str, Any]:
    """
    Validate one rule and return a normalized copy.

    The input shape is the rule output contract owned by Pragathi
    (``.planning/contracts/rule_schema.md``). Unknown extra fields (for
    example ``window`` or ``lifecycle``) are preserved so callers can use
    them for filtering or display.

    Parameters
    ----------
    rule : Mapping[str, Any]
        One rule with at least the fields in :data:`REQUIRED_RULE_FIELDS`.

    Returns
    -------
    dict[str, Any]
        A copy with ``antecedent``/``consequent`` as ``list[str]`` and
        ``support``/``confidence``/``lift`` as floats.

    Raises
    ------
    ValueError
        If the rule is not a mapping, is missing a required field, or holds
        an invalid item list or metric.
    """
    if not isinstance(rule, Mapping):
        raise ValueError("rule must be a mapping (use DataFrame.to_dict('records'))")

    missing = [field for field in REQUIRED_RULE_FIELDS if field not in rule]
    if missing:
        raise ValueError(f"missing required field(s): {', '.join(missing)}")

    normalized: dict[str, Any] = dict(rule)
    normalized["rule_id"] = _as_non_empty_str(rule["rule_id"], "rule_id")
    normalized["antecedent"] = _as_items(rule["antecedent"], "antecedent")
    normalized["consequent"] = _as_items(rule["consequent"], "consequent")

    for metric in ("support", "confidence", "lift"):
        normalized[metric] = _as_metric(rule[metric], metric)

    for metric in ("support", "confidence"):
        if normalized[metric] > 1.0:
            raise ValueError(f"{metric} must be between 0 and 1")

    return normalized


def validate_rules(rules: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """
    Validate an iterable of rules and return normalized copies.

    Parameters
    ----------
    rules : Iterable[Mapping[str, Any]]
        Rules produced by the mining module. A pandas DataFrame is *not* an
        iterable of rules; pass ``frame.to_dict("records")`` instead.

    Returns
    -------
    list[dict[str, Any]]
        Normalized rules, in input order.

    Raises
    ------
    ValueError
        If ``rules`` is a single mapping, is not iterable, contains an
        invalid rule, or reuses a ``rule_id``.
    """
    if isinstance(rules, Mapping) or isinstance(rules, (str, bytes)) or not isinstance(rules, IterableABC):
        raise ValueError("rules must be an iterable of rule mappings")

    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for index, rule in enumerate(rules):
        try:
            candidate = normalize_rule(rule)
        except ValueError as exc:
            raise ValueError(f"rules[{index}]: {exc}") from exc

        rule_id = candidate["rule_id"]
        if rule_id in seen_ids:
            raise ValueError(f"rules[{index}]: duplicate rule_id {rule_id!r}")
        seen_ids.add(rule_id)
        normalized.append(candidate)

    return normalized


def validate_popularity(popularity: Mapping[str, float] | None) -> dict[str, float]:
    """
    Validate the optional popularity scores used by the K4 fallback.

    Parameters
    ----------
    popularity : Mapping[str, float] | None
        StockCode → popularity score (for example a training-set basket
        count). ``None`` means "no fallback data available".

    Returns
    -------
    dict[str, float]
        A validated copy, or an empty dict when ``popularity`` is ``None``.

    Raises
    ------
    ValueError
        If ``popularity`` is not a mapping or contains an invalid code/score.
    """
    if popularity is None:
        return {}
    if not isinstance(popularity, Mapping):
        raise ValueError("popularity must be a mapping of StockCode to a non-negative score")

    validated: dict[str, float] = {}
    for product, score in popularity.items():
        code = _as_non_empty_str(product, "popularity key")
        validated[code] = _as_metric(score, f"popularity[{code!r}]")

    return validated


def _validate_k(k: int) -> None:
    """Raise ``ValueError`` unless ``k`` is a positive integer (not a bool)."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")


def _match_normalized(
    cart: list[str],
    rules: list[dict[str, Any]],
) -> list[MatchCandidate]:
    """
    Match already-validated rules against an already-normalized cart.

    A rule matches only when **every** antecedent item is in the cart (set
    semantics). Each consequent product not already in the cart becomes one
    candidate; repeated consequent entries within a rule are collapsed, while
    the same product from different rules is kept for K3 to resolve.

    Parameters
    ----------
    cart : list[str]
        Output of :func:`normalize_cart`.
    rules : list[dict[str, Any]]
        Output of :func:`validate_rules`.

    Returns
    -------
    list[MatchCandidate]
        Candidates in rule input order, then consequent order. Empty when no
        rule matches or every consequent product is already in the cart.
    """
    cart_set = set(cart)
    candidates: list[MatchCandidate] = []

    for rule in rules:
        if not set(rule["antecedent"]).issubset(cart_set):
            continue

        seen_products: set[str] = set()
        for product in rule["consequent"]:
            if product in cart_set or product in seen_products:
                continue
            seen_products.add(product)
            candidates.append(
                {
                    "product": product,
                    "rule_id": rule["rule_id"],
                    "antecedent": list(rule["antecedent"]),
                    "consequent": list(rule["consequent"]),
                    "support": rule["support"],
                    "confidence": rule["confidence"],
                    "lift": rule["lift"],
                }
            )

    return candidates


def match_rules(
    cart_items: Sequence[str],
    rules: Iterable[Mapping[str, Any]],
) -> list[MatchCandidate]:
    """
    Return raw candidates from rules whose full antecedent is in the cart.

    This is the K2 implementation of contract steps 1–3
    (``docs/recommender_contract.md`` §4):

    1. Validate and normalize the cart (duplicates removed, empty allowed).
    2. Keep a rule only when every ``antecedent`` item is in the cart.
    3. Expand each matching rule's ``consequent`` into candidates, skipping
       products already in the cart.

    It deliberately does **not** rank, explain, resolve duplicate products
    across rules, truncate to ``k`` or apply the popularity fallback. K3
    provides :func:`rank_candidates` for the first three; K4 applies the
    fallback inside :func:`recommend`, the stable end-to-end entry point.

    Parameters
    ----------
    cart_items : Sequence[str]
        StockCodes in the user's cart.
    rules : Iterable[Mapping[str, Any]]
        Association rules from the mining module (record form).

    Returns
    -------
    list[MatchCandidate]
        One candidate per new consequent product per matching rule.

    Raises
    ------
    ValueError
        If the cart or any rule violates the K1 contract.
    """
    cart = normalize_cart(cart_items)
    normalized_rules = validate_rules(rules)
    return _match_normalized(cart, normalized_rules)


def _format_items(items: Sequence[str]) -> str:
    """
    Join StockCodes exactly as required by the explanation format.

    One item is returned as-is; two items are joined with ``", "``; three or
    more items use ``", "`` except the final pair, which is joined by
    ``" and "`` (contract §3.3).
    """
    values = list(items)
    if not values:
        return ""
    if len(values) == 1:
        return values[0]
    if len(values) == 2:
        return ", ".join(values)
    return ", ".join(values[:-1]) + " and " + values[-1]


def _explain(candidate: MatchCandidate) -> str:
    """Build the plain-language sentence from a candidate's real metrics."""
    return EXPLANATION_TEMPLATE.format(
        trigger_items=_format_items(candidate["antecedent"]),
        consequent=_format_items(candidate["consequent"]),
        support=candidate["support"],
        confidence=candidate["confidence"],
        lift=candidate["lift"],
    )


def _preference_key(candidate: MatchCandidate) -> tuple[float, float, float, str]:
    """Best-rule key used for duplicate resolution (ascending comparison)."""
    return (
        -candidate["lift"],
        -candidate["confidence"],
        -candidate["support"],
        candidate["rule_id"],
    )


def _rank_key(candidate: MatchCandidate) -> tuple[float, float, float, str]:
    """Final candidate order (ascending comparison of negated metrics)."""
    return (
        -candidate["lift"],
        -candidate["confidence"],
        -candidate["support"],
        candidate["product"],
    )


def _rank_normalized(
    candidates: Sequence[MatchCandidate],
    k: int,
) -> list[Suggestion]:
    """Resolve duplicates, rank, truncate and explain validated candidates."""
    best_by_product: dict[str, MatchCandidate] = {}
    for candidate in candidates:
        product = candidate["product"]
        current = best_by_product.get(product)
        if current is None or _preference_key(candidate) < _preference_key(current):
            best_by_product[product] = candidate

    ranked = sorted(best_by_product.values(), key=_rank_key)
    suggestions: list[Suggestion] = []
    for rank, candidate in enumerate(ranked[:k], start=1):
        suggestions.append(
            {
                "product": candidate["product"],
                "rank": rank,
                "rule_id": candidate["rule_id"],
                "antecedent": list(candidate["antecedent"]),
                "consequent": list(candidate["consequent"]),
                "support": candidate["support"],
                "confidence": candidate["confidence"],
                "lift": candidate["lift"],
                "explanation": _explain(candidate),
            }
        )
    return suggestions


def _fallback_normalized(
    cart: Sequence[str],
    popularity: Mapping[str, float],
    k: int,
) -> list[Suggestion]:
    """
    Build popularity-ranked suggestions for a cart with no rule candidates.

    Implements contract step 8 (``docs/recommender_contract.md`` §4): eligible
    products are those not already in the cart, ordered by popularity desc and
    then ``product asc``, and truncated to ``k``. Fallback suggestions carry
    neutral placeholders for the rule-specific fields (``rule_id=""``,
    ``antecedent=[]``, zero metrics) because no rule produced them; their
    explanation is ``"Popular item: <product>."``.

    Parameters
    ----------
    cart : Sequence[str]
        Output of :func:`normalize_cart`.
    popularity : Mapping[str, float]
        Output of :func:`validate_popularity`.
    k : int
        Maximum number of suggestions.

    Returns
    -------
    list[Suggestion]
        Popularity-ranked suggestions, possibly empty when no eligible
        product exists.
    """
    cart_set = set(cart)
    eligible = [
        (product, score)
        for product, score in popularity.items()
        if product not in cart_set
    ]
    eligible.sort(key=lambda item: (-item[1], item[0]))

    suggestions: list[Suggestion] = []
    for rank, (product, _score) in enumerate(eligible[:k], start=1):
        suggestions.append(
            {
                "product": product,
                "rank": rank,
                "rule_id": "",
                "antecedent": [],
                "consequent": [product],
                "support": 0.0,
                "confidence": 0.0,
                "lift": 0.0,
                "explanation": _FALLBACK_EXPLANATION_TEMPLATE.format(
                    product=product
                ),
            }
        )
    return suggestions


def _normalize_candidate(candidate: Any, index: int) -> MatchCandidate:
    """Validate one raw candidate and return a normalized copy."""
    if not isinstance(candidate, Mapping):
        raise ValueError(f"candidates[{index}] must be a mapping")

    try:
        rule = normalize_rule(candidate)
    except ValueError as exc:
        raise ValueError(f"candidates[{index}]: {exc}") from exc

    product = _as_non_empty_str(
        candidate.get("product"), f"candidates[{index}].product"
    )
    if product not in rule["consequent"]:
        raise ValueError(
            f"candidates[{index}].product must be one of its consequent items"
        )

    return {
        "product": product,
        "rule_id": rule["rule_id"],
        "antecedent": rule["antecedent"],
        "consequent": rule["consequent"],
        "support": rule["support"],
        "confidence": rule["confidence"],
        "lift": rule["lift"],
    }


def rank_candidates(
    candidates: Iterable[Mapping[str, Any]],
    k: int = DEFAULT_K,
) -> list[Suggestion]:
    """
    Resolve duplicate products, rank candidates and add explanations (K3).

    This implements contract steps 4–7
    (``docs/recommender_contract.md`` §4):

    4. When several candidates suggest the same product, keep the best rule by
       ``(lift desc, confidence desc, support desc, rule_id asc)``.
    5. Sort by ``lift desc``, ``confidence desc``, ``support desc`` and
       ``product asc``.
    6. Keep the first ``k`` and assign ``rank = 1..n``.
    7. Build each explanation from the selected rule's real metrics.

    The popularity fallback (step 8) is implemented separately inside
    :func:`recommend`. This helper does not mutate the input candidates.

    Parameters
    ----------
    candidates : Iterable[Mapping[str, Any]]
        Raw :class:`MatchCandidate` records, typically from
        :func:`match_rules`. A single mapping is not accepted; pass a list.
    k : int, optional
        Maximum number of suggestions, by default :data:`DEFAULT_K`.

    Returns
    -------
    list[Suggestion]
        Ranked suggestions, each with a plain-language explanation.

    Raises
    ------
    ValueError
        If ``k`` is not a positive integer or a candidate is malformed.
    """
    _validate_k(k)

    if (
        isinstance(candidates, Mapping)
        or isinstance(candidates, (str, bytes))
        or not isinstance(candidates, IterableABC)
    ):
        raise ValueError("candidates must be an iterable of candidate mappings")

    normalized = [
        _normalize_candidate(candidate, index)
        for index, candidate in enumerate(candidates)
    ]
    return _rank_normalized(normalized, k)


def recommend(
    cart_items: Sequence[str],
    rules: Iterable[Mapping[str, Any]],
    k: int = DEFAULT_K,
    popularity: Mapping[str, float] | None = None,
) -> RecommendationResult:
    """
    Return ranked, explained product suggestions for a cart.

    This is the stable entry point consumed by the Streamlit Recommend tab
    and by the K5–K7 evaluation code. K1 validates every argument and fixes
    the behaviour below; K2 implements matching/exclusion, K3 implements
    duplicate resolution, ranking, truncation and explanations, and K4
    implements the popularity fallback for carts with no matching rules.

    Algorithm (fixed by ``docs/recommender_contract.md``)
    ------------------------------------------------------
    1. Normalize the cart (duplicates removed, empty cart allowed).
    2. A rule matches when **every** item in its ``antecedent`` is in the
       cart. Antecedent order and duplicates are irrelevant (set semantics).
    3. Each product in the rule's ``consequent`` becomes a candidate unless
       it is already in the cart. When several rules suggest the same
       product, keep the best rule by (lift, confidence, support, rule_id).
    4. Rank candidates by lift desc, confidence desc, support desc, product
       asc; keep the first ``k``; assign ``rank`` 1..n.
    5. Build ``explanation`` from that rule's real metrics using
       :data:`EXPLANATION_TEMPLATE`.
    6. If no rule produces a candidate, use the popularity fallback:
       products not in the cart ordered by popularity desc, product asc,
       truncated to ``k``; set ``fallback_used`` to ``True``. Fallback
       suggestions use ``rule_id=""``, an empty ``antecedent``,
       ``consequent=[product]``, zero rule metrics and a
       ``"Popular item: <product>."`` explanation.

    Parameters
    ----------
    cart_items : Sequence[str]
        StockCodes in the user's cart.
    rules : Iterable[Mapping[str, Any]]
        Association rules from the mining module.
    k : int, optional
        Maximum number of suggestions, by default :data:`DEFAULT_K`.
    popularity : Mapping[str, float] | None, optional
        Training-set popularity scores for the cold-start fallback. ``None``
        or an empty mapping means no fallback data: ``fallback_used`` is still
        ``True`` and ``suggestions`` is empty.

    Returns
    -------
    RecommendationResult
        ``{"suggestions": [...], "fallback_used": bool,
        "explanation_template": EXPLANATION_TEMPLATE}``.

    Raises
    ------
    ValueError
        If any argument violates the contract (bad cart item, malformed
        rule, ``k <= 0``, invalid popularity score).
    """
    cart = normalize_cart(cart_items)
    normalized_rules = validate_rules(rules)
    normalized_popularity = validate_popularity(popularity)
    _validate_k(k)

    candidates = _match_normalized(cart, normalized_rules)
    if candidates:
        return {
            "suggestions": _rank_normalized(candidates, k),
            "fallback_used": False,
            "explanation_template": EXPLANATION_TEMPLATE,
        }

    return {
        "suggestions": _fallback_normalized(cart, normalized_popularity, k),
        "fallback_used": True,
        "explanation_template": EXPLANATION_TEMPLATE,
    }


__all__ = [
    "DEFAULT_K",
    "EXPLANATION_TEMPLATE",
    "MatchCandidate",
    "REQUIRED_RULE_FIELDS",
    "RecommendationResult",
    "Suggestion",
    "match_rules",
    "normalize_cart",
    "normalize_rule",
    "rank_candidates",
    "recommend",
    "validate_popularity",
    "validate_rules",
]
