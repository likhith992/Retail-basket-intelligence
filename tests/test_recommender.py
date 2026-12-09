"""
Unit tests for the recommender contract (K1), antecedent matching (K2),
ranking/explanation generation (K3) and the popularity fallback (K4).

K1 tests cover the contract surface: typed result shapes, validation of carts /
rules / popularity, and the fixed explanation template. K2 tests cover
antecedent matching and cart exclusion. K3 tests cover duplicate resolution,
ranking, top-K truncation and explanation sentences. K4 tests cover the
popularity fallback, including cart exclusion, ordering, truncation and the
neutral non-rule suggestion fields. K8 fixture tests exercise recommender
logic end-to-end with rule fixtures, confirming every recommender unit test
passes.
"""

from __future__ import annotations

import math
import string

import pytest

from src.recommender import (
    DEFAULT_K,
    EXPLANATION_TEMPLATE,
    REQUIRED_RULE_FIELDS,
    MatchCandidate,
    RecommendationResult,
    Suggestion,
    match_rules,
    normalize_cart,
    normalize_rule,
    rank_candidates,
    recommend,
    validate_popularity,
    validate_rules,
)


def make_tea_rule() -> dict:
    """Reference Tea -> Biscuits fixture from rule_schema.md."""
    return {
        "rule_id": "R-TEA-BISCUIT",
        "antecedent": ["TEA"],
        "consequent": ["BISCUITS"],
        "support": 0.10,
        "confidence": 0.50,
        "lift": 2.0,
    }


def make_rule(
    rule_id: str,
    antecedent: list[str],
    consequent: list[str],
    *,
    support: float = 0.10,
    confidence: float = 0.50,
    lift: float = 2.0,
) -> dict:
    """Build a valid rule record for the K2/K3 matching tests."""
    return {
        "rule_id": rule_id,
        "antecedent": list(antecedent),
        "consequent": list(consequent),
        "support": support,
        "confidence": confidence,
        "lift": lift,
    }


def make_candidate(
    product: str = "BISCUITS",
    rule_id: str | None = None,
    antecedent: list[str] | None = None,
    consequent: list[str] | None = None,
    *,
    support: float = 0.10,
    confidence: float = 0.50,
    lift: float = 2.0,
) -> dict:
    """Build a raw MatchCandidate record for the K3 ranking tests."""
    return {
        "product": product,
        "rule_id": rule_id if rule_id is not None else f"R-{product}",
        "antecedent": list(antecedent) if antecedent is not None else ["TEA"],
        "consequent": list(consequent) if consequent is not None else [product],
        "support": support,
        "confidence": confidence,
        "lift": lift,
    }


def make_tea_biscuits_baskets():
    """Build the 10-basket Tea -> Biscuits fixture used by the P2 hand-off tests."""
    import pandas as pd

    rows = [
        {"TEA": True, "BISCUITS": True},
        {"TEA": True, "BISCUITS": True},
        {"TEA": True, "BISCUITS": False},
        {"TEA": True, "BISCUITS": False},
        {"TEA": False, "BISCUITS": True},
        {"TEA": False, "BISCUITS": True},
        {"TEA": False, "BISCUITS": False},
        {"TEA": False, "BISCUITS": False},
        {"TEA": False, "BISCUITS": False},
        {"TEA": False, "BISCUITS": False},
    ]
    return pd.DataFrame(
        rows,
        index=[f"INV{index:02d}" for index in range(1, len(rows) + 1)],
    )


# ---------------------------------------------------------------------------
# Contract constants and typed shapes
# ---------------------------------------------------------------------------


def test_default_k_is_positive():
    assert DEFAULT_K == 5
    assert isinstance(DEFAULT_K, int) and DEFAULT_K > 0


def test_required_rule_fields_match_rule_schema():
    assert set(REQUIRED_RULE_FIELDS) == {
        "rule_id",
        "antecedent",
        "consequent",
        "support",
        "confidence",
        "lift",
    }


def test_explanation_template_placeholders():
    fields = {
        field_name
        for _, field_name, _, _ in string.Formatter().parse(EXPLANATION_TEMPLATE)
        if field_name is not None
    }
    assert fields == {"trigger_items", "consequent", "support", "confidence", "lift"}


def test_explanation_template_renders_fixture_values():
    rendered = EXPLANATION_TEMPLATE.format(
        trigger_items="TEA",
        consequent="BISCUITS",
        support=0.10,
        confidence=0.50,
        lift=2.0,
    )
    assert rendered == (
        "Because TEA are in your cart, we suggest BISCUITS. "
        "Support: 0.100, Confidence: 0.500, Lift: 2.00."
    )


def test_suggestion_required_keys():
    assert Suggestion.__required_keys__ == frozenset(
        {
            "product",
            "rank",
            "rule_id",
            "antecedent",
            "consequent",
            "support",
            "confidence",
            "lift",
            "explanation",
        }
    )


def test_recommendation_result_required_keys():
    assert RecommendationResult.__required_keys__ == frozenset(
        {"suggestions", "fallback_used", "explanation_template"}
    )


# ---------------------------------------------------------------------------
# Cart validation
# ---------------------------------------------------------------------------


def test_normalize_cart_removes_duplicates_and_keeps_first_seen_order():
    assert normalize_cart(["b", "a", "b", "c", "a"]) == ["b", "a", "c"]


def test_normalize_cart_allows_empty_cart():
    assert normalize_cart([]) == []


def test_normalize_cart_accepts_tuple():
    assert normalize_cart(("a", "b")) == ["a", "b"]


@pytest.mark.parametrize("bad_cart", ["abc", b"abc", 123, None])
def test_normalize_cart_rejects_non_sequence(bad_cart):
    with pytest.raises(ValueError, match="cart_items"):
        normalize_cart(bad_cart)


@pytest.mark.parametrize("bad_item", ["", None, 7, b"a"])
def test_normalize_cart_rejects_invalid_items(bad_item):
    with pytest.raises(ValueError, match=r"cart_items\[0\]"):
        normalize_cart([bad_item])


# ---------------------------------------------------------------------------
# Rule validation
# ---------------------------------------------------------------------------


def test_normalize_rule_accepts_fixture_and_coerces_metrics():
    rule = normalize_rule(make_tea_rule())
    assert rule["antecedent"] == ["TEA"]
    assert rule["consequent"] == ["BISCUITS"]
    assert isinstance(rule["support"], float)
    assert isinstance(rule["confidence"], float)
    assert isinstance(rule["lift"], float)
    assert rule["support"] == pytest.approx(0.10)
    assert rule["confidence"] == pytest.approx(0.50)
    assert rule["lift"] == pytest.approx(2.0)


def test_normalize_rule_preserves_optional_fields():
    source = make_tea_rule()
    source["window"] = "2011-01"
    source["lifecycle"] = "stable"
    rule = normalize_rule(source)
    assert rule["window"] == "2011-01"
    assert rule["lifecycle"] == "stable"


def test_normalize_rule_accepts_antecedent_tuple():
    source = make_tea_rule()
    source["antecedent"] = ("TEA",)
    assert normalize_rule(source)["antecedent"] == ["TEA"]


@pytest.mark.parametrize("missing_field", REQUIRED_RULE_FIELDS)
def test_normalize_rule_rejects_missing_required_field(missing_field):
    source = make_tea_rule()
    del source[missing_field]
    with pytest.raises(ValueError, match=missing_field):
        normalize_rule(source)


def test_normalize_rule_rejects_non_mapping():
    with pytest.raises(ValueError, match="mapping"):
        normalize_rule("not a rule")


@pytest.mark.parametrize("field", ["antecedent", "consequent"])
def test_normalize_rule_rejects_empty_item_list(field):
    source = make_tea_rule()
    source[field] = []
    with pytest.raises(ValueError, match=field):
        normalize_rule(source)


@pytest.mark.parametrize("field", ["antecedent", "consequent"])
def test_normalize_rule_rejects_bare_string_items(field):
    source = make_tea_rule()
    source[field] = "TEA"
    with pytest.raises(ValueError, match=field):
        normalize_rule(source)


@pytest.mark.parametrize("metric", ["support", "confidence", "lift"])
@pytest.mark.parametrize("bad_value", [-0.1, math.inf, math.nan, "0.5", True])
def test_normalize_rule_rejects_bad_metrics(metric, bad_value):
    source = make_tea_rule()
    source[metric] = bad_value
    with pytest.raises(ValueError, match=metric):
        normalize_rule(source)


@pytest.mark.parametrize("metric", ["support", "confidence"])
def test_normalize_rule_rejects_probability_above_one(metric):
    source = make_tea_rule()
    source[metric] = 1.01
    with pytest.raises(ValueError, match=f"{metric} must be between 0 and 1"):
        normalize_rule(source)


def test_normalize_rule_accepts_boundary_metrics():
    source = make_tea_rule()
    source["support"] = 0
    source["confidence"] = 1
    source["lift"] = 0
    rule = normalize_rule(source)
    assert rule["support"] == 0.0
    assert rule["confidence"] == 1.0
    assert rule["lift"] == 0.0


def test_validate_rules_returns_normalized_list():
    rules = validate_rules([make_tea_rule()])
    assert len(rules) == 1
    assert rules[0]["rule_id"] == "R-TEA-BISCUIT"


def test_validate_rules_accepts_empty_iterable():
    assert validate_rules([]) == []


def test_validate_rules_rejects_single_mapping():
    with pytest.raises(ValueError, match="iterable"):
        validate_rules(make_tea_rule())


def test_validate_rules_rejects_duplicate_rule_ids():
    duplicate = make_tea_rule()
    with pytest.raises(ValueError, match="duplicate rule_id"):
        validate_rules([make_tea_rule(), duplicate])


def test_validate_rules_reports_rule_index():
    bad = make_tea_rule()
    del bad["support"]
    with pytest.raises(ValueError, match=r"rules\[1\]"):
        validate_rules([make_tea_rule(), bad])


# ---------------------------------------------------------------------------
# Popularity validation
# ---------------------------------------------------------------------------


def test_validate_popularity_none_becomes_empty_mapping():
    assert validate_popularity(None) == {}


def test_validate_popularity_accepts_valid_scores():
    assert validate_popularity({"TEA": 10, "BISCUITS": 7.5}) == {
        "TEA": 10.0,
        "BISCUITS": 7.5,
    }


@pytest.mark.parametrize("bad_score", [-1, math.inf, math.nan, "10", True])
def test_validate_popularity_rejects_bad_scores(bad_score):
    with pytest.raises(ValueError, match="popularity"):
        validate_popularity({"TEA": bad_score})


def test_validate_popularity_rejects_non_mapping():
    with pytest.raises(ValueError, match="mapping"):
        validate_popularity([("TEA", 1)])


# ---------------------------------------------------------------------------
# K2: antecedent matching and cart exclusion
# ---------------------------------------------------------------------------


def test_match_rules_returns_candidate_for_full_single_item_antecedent():
    candidates = match_rules(["TEA"], [make_tea_rule()])

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate["product"] == "BISCUITS"
    assert candidate["rule_id"] == "R-TEA-BISCUIT"
    assert candidate["antecedent"] == ["TEA"]
    assert candidate["consequent"] == ["BISCUITS"]
    assert candidate["support"] == pytest.approx(0.10)
    assert candidate["confidence"] == pytest.approx(0.50)
    assert candidate["lift"] == pytest.approx(2.0)


def test_match_rules_requires_every_antecedent_item():
    rule = make_rule("R-TEA-MILK-CAKE", ["TEA", "MILK"], ["CAKE"])

    assert match_rules(["TEA"], [rule]) == []
    assert match_rules(["MILK"], [rule]) == []

    candidates = match_rules(["TEA", "MILK"], [rule])
    assert [candidate["product"] for candidate in candidates] == ["CAKE"]


def test_match_rules_ignores_antecedent_order_and_duplicate_cart_items():
    rule = make_rule("R-A-B-C", ["A", "B"], ["C"])

    candidates = match_rules(["B", "A", "B"], [rule])
    assert [candidate["product"] for candidate in candidates] == ["C"]


def test_match_rules_excludes_cart_items_from_consequent():
    rule = make_rule("R-TEA-BISCUIT-CAKE", ["TEA"], ["BISCUITS", "CAKE"])

    candidates = match_rules(["TEA", "CAKE"], [rule])

    assert [candidate["product"] for candidate in candidates] == ["BISCUITS"]
    assert candidates[0]["consequent"] == ["BISCUITS", "CAKE"]


def test_match_rules_returns_no_candidate_when_every_consequent_is_in_cart():
    assert match_rules(["TEA", "BISCUITS"], [make_tea_rule()]) == []


def test_match_rules_returns_no_candidate_for_empty_cart():
    assert match_rules([], [make_tea_rule()]) == []


def test_match_rules_returns_no_candidate_for_empty_rules():
    assert match_rules(["TEA"], []) == []


def test_match_rules_expands_multi_item_consequent():
    rule = make_rule("R-TEA-BISCUIT-CAKE", ["TEA"], ["BISCUITS", "CAKE"])

    candidates = match_rules(["TEA"], [rule])

    assert [candidate["product"] for candidate in candidates] == [
        "BISCUITS",
        "CAKE",
    ]


def test_match_rules_collapses_repeated_consequent_items():
    rule = make_rule("R-TEA-DUPLICATE", ["TEA"], ["BISCUITS", "BISCUITS"])

    candidates = match_rules(["TEA"], [rule])

    assert [candidate["product"] for candidate in candidates] == ["BISCUITS"]


def test_match_rules_keeps_candidates_from_every_matching_rule():
    biscuit_rule = make_rule("R-TEA-BISCUIT", ["TEA"], ["BISCUITS"])
    cake_rule = make_rule("R-TEA-CAKE", ["TEA"], ["CAKE"])

    candidates = match_rules(["TEA"], [biscuit_rule, cake_rule])

    assert [candidate["product"] for candidate in candidates] == [
        "BISCUITS",
        "CAKE",
    ]
    assert [candidate["rule_id"] for candidate in candidates] == [
        "R-TEA-BISCUIT",
        "R-TEA-CAKE",
    ]


def test_match_rules_returns_raw_candidates_without_rank_or_explanation():
    candidates = match_rules(["TEA"], [make_tea_rule()])

    assert set(candidates[0]) == set(MatchCandidate.__required_keys__)
    assert "rank" not in candidates[0]
    assert "explanation" not in candidates[0]


def test_match_rules_does_not_mutate_rules():
    rule = make_tea_rule()
    original = {
        key: list(value) if isinstance(value, list) else value
        for key, value in rule.items()
    }

    match_rules(["TEA"], [rule])

    assert rule == original


def test_match_rules_validates_cart():
    with pytest.raises(ValueError, match="cart_items"):
        match_rules("TEA", [make_tea_rule()])


def test_match_rules_validates_rules():
    bad = make_tea_rule()
    del bad["support"]

    with pytest.raises(ValueError, match="support"):
        match_rules(["TEA"], [bad])


def test_match_rules_accepts_p2_rule_records():
    from src.mining import mine_rules, rules_to_records

    rules = mine_rules(
        make_tea_biscuits_baskets(),
        min_support=0.20,
        min_confidence=0.50,
        min_lift=1.0,
    )
    candidates = match_rules(["TEA"], rules_to_records(rules))

    assert [candidate["product"] for candidate in candidates] == ["BISCUITS"]
    assert candidates[0]["rule_id"].startswith("R-")


# ---------------------------------------------------------------------------
# K3: duplicate resolution, ranking, truncation and explanations
# ---------------------------------------------------------------------------


def test_recommend_returns_ranked_explained_fixture_suggestion():
    result = recommend(["TEA"], [make_tea_rule()])

    assert result == {
        "suggestions": [
            {
                "product": "BISCUITS",
                "rank": 1,
                "rule_id": "R-TEA-BISCUIT",
                "antecedent": ["TEA"],
                "consequent": ["BISCUITS"],
                "support": 0.10,
                "confidence": 0.50,
                "lift": 2.0,
                "explanation": (
                    "Because TEA are in your cart, we suggest BISCUITS. "
                    "Support: 0.100, Confidence: 0.500, Lift: 2.00."
                ),
            }
        ],
        "fallback_used": False,
        "explanation_template": EXPLANATION_TEMPLATE,
    }


def test_recommend_ranks_by_lift_then_confidence_then_support_then_product():
    rules = [
        make_rule("R-LOW", ["TEA"], ["LOW"], lift=2.0, confidence=0.9, support=0.2),
        make_rule("R-HIGH", ["TEA"], ["HIGH"], lift=3.0, confidence=0.1, support=0.1),
        make_rule("R-MID", ["TEA"], ["MID"], lift=3.0, confidence=0.5, support=0.1),
        make_rule("R-AAA", ["TEA"], ["AAA"], lift=3.0, confidence=0.5, support=0.1),
    ]

    result = recommend(["TEA"], rules)

    assert [suggestion["product"] for suggestion in result["suggestions"]] == [
        "AAA",
        "MID",
        "HIGH",
        "LOW",
    ]
    assert [suggestion["rank"] for suggestion in result["suggestions"]] == [
        1,
        2,
        3,
        4,
    ]


def test_recommend_uses_confidence_as_second_ranking_key():
    rules = [
        make_rule("R-LOW", ["TEA"], ["LOW"], lift=2.0, confidence=0.4, support=0.2),
        make_rule("R-HIGH", ["TEA"], ["HIGH"], lift=2.0, confidence=0.6, support=0.1),
    ]

    result = recommend(["TEA"], rules)

    assert [suggestion["product"] for suggestion in result["suggestions"]] == [
        "HIGH",
        "LOW",
    ]


def test_recommend_uses_support_as_third_ranking_key():
    rules = [
        make_rule("R-LOW", ["TEA"], ["LOW"], lift=2.0, confidence=0.5, support=0.1),
        make_rule("R-HIGH", ["TEA"], ["HIGH"], lift=2.0, confidence=0.5, support=0.3),
    ]

    result = recommend(["TEA"], rules)

    assert [suggestion["product"] for suggestion in result["suggestions"]] == [
        "HIGH",
        "LOW",
    ]


def test_recommend_resolves_duplicate_product_to_best_rule_by_lift():
    rules = [
        make_rule(
            "R-LOW",
            ["TEA"],
            ["BISCUITS"],
            lift=2.0,
            confidence=0.9,
            support=0.3,
        ),
        make_rule(
            "R-HIGH",
            ["TEA"],
            ["BISCUITS"],
            lift=3.0,
            confidence=0.1,
            support=0.1,
        ),
    ]

    result = recommend(["TEA"], rules)

    assert len(result["suggestions"]) == 1
    suggestion = result["suggestions"][0]
    assert suggestion["rule_id"] == "R-HIGH"
    assert suggestion["lift"] == 3.0


def test_recommend_duplicate_resolution_uses_confidence_then_support():
    confidence_rules = [
        make_rule(
            "R-SUPPORT",
            ["TEA"],
            ["BISCUITS"],
            lift=2.0,
            confidence=0.5,
            support=0.3,
        ),
        make_rule(
            "R-CONFIDENCE",
            ["TEA"],
            ["BISCUITS"],
            lift=2.0,
            confidence=0.7,
            support=0.1,
        ),
    ]
    support_rules = [
        make_rule(
            "R-LOW",
            ["TEA"],
            ["BISCUITS"],
            lift=2.0,
            confidence=0.5,
            support=0.1,
        ),
        make_rule(
            "R-HIGH",
            ["TEA"],
            ["BISCUITS"],
            lift=2.0,
            confidence=0.5,
            support=0.3,
        ),
    ]

    assert recommend(["TEA"], confidence_rules)["suggestions"][0]["rule_id"] == (
        "R-CONFIDENCE"
    )
    assert recommend(["TEA"], support_rules)["suggestions"][0]["rule_id"] == "R-HIGH"


def test_recommend_resolves_duplicate_product_ties_by_rule_id():
    rules = [
        make_rule("R-B", ["TEA"], ["BISCUITS"]),
        make_rule("R-A", ["TEA"], ["BISCUITS"]),
    ]

    result = recommend(["TEA"], rules)

    assert len(result["suggestions"]) == 1
    assert result["suggestions"][0]["rule_id"] == "R-A"


def test_recommend_truncates_to_k_and_returns_ranks_1_to_n():
    rules = [
        make_rule("R-A", ["TEA"], ["A"], lift=3.0),
        make_rule("R-B", ["TEA"], ["B"], lift=2.0),
        make_rule("R-C", ["TEA"], ["C"], lift=1.0),
    ]

    result = recommend(["TEA"], rules, k=2)

    assert [suggestion["product"] for suggestion in result["suggestions"]] == [
        "A",
        "B",
    ]
    assert [suggestion["rank"] for suggestion in result["suggestions"]] == [1, 2]


def test_recommend_returns_all_candidates_when_k_is_larger():
    rules = [
        make_rule("R-A", ["TEA"], ["A"], lift=3.0),
        make_rule("R-B", ["TEA"], ["B"], lift=2.0),
        make_rule("R-C", ["TEA"], ["C"], lift=1.0),
    ]

    result = recommend(["TEA"], rules, k=10)

    assert [suggestion["product"] for suggestion in result["suggestions"]] == [
        "A",
        "B",
        "C",
    ]
    assert [suggestion["rank"] for suggestion in result["suggestions"]] == [1, 2, 3]


def test_recommend_explains_two_item_antecedent():
    rule = make_rule("R-TEA-MILK-BISCUIT", ["TEA", "MILK"], ["BISCUITS"])

    result = recommend(["TEA", "MILK"], [rule])

    assert result["suggestions"][0]["explanation"] == (
        "Because TEA, MILK are in your cart, we suggest BISCUITS. "
        "Support: 0.100, Confidence: 0.500, Lift: 2.00."
    )


def test_recommend_explains_two_item_consequent():
    rule = make_rule("R-TEA-BISCUIT-CAKE", ["TEA"], ["BISCUITS", "CAKE"])

    result = recommend(["TEA"], [rule])

    expected = (
        "Because TEA are in your cart, we suggest BISCUITS, CAKE. "
        "Support: 0.100, Confidence: 0.500, Lift: 2.00."
    )
    assert [suggestion["product"] for suggestion in result["suggestions"]] == [
        "BISCUITS",
        "CAKE",
    ]
    assert all(
        suggestion["explanation"] == expected
        for suggestion in result["suggestions"]
    )


def test_recommend_explains_three_item_lists_with_and():
    rule = make_rule("R-ABC-DEF", ["A", "B", "C"], ["D", "E", "F"])

    result = recommend(["A", "B", "C"], [rule])

    expected = (
        "Because A, B and C are in your cart, we suggest D, E and F. "
        "Support: 0.100, Confidence: 0.500, Lift: 2.00."
    )
    assert [suggestion["product"] for suggestion in result["suggestions"]] == [
        "D",
        "E",
        "F",
    ]
    assert all(
        suggestion["explanation"] == expected
        for suggestion in result["suggestions"]
    )


def test_recommend_ignores_popularity_when_rules_match():
    result = recommend(
        ["TEA"],
        [make_tea_rule()],
        popularity={"MILK": 100.0},
    )

    assert result["fallback_used"] is False
    assert [suggestion["product"] for suggestion in result["suggestions"]] == [
        "BISCUITS"
    ]


def test_recommend_accepts_p2_mined_records_and_explains():
    from src.mining import mine_rules, rules_to_records

    rules = mine_rules(
        make_tea_biscuits_baskets(),
        min_support=0.20,
        min_confidence=0.50,
        min_lift=1.0,
    )
    result = recommend(["TEA"], rules_to_records(rules))

    assert [suggestion["product"] for suggestion in result["suggestions"]] == [
        "BISCUITS"
    ]
    assert result["suggestions"][0]["explanation"] == (
        "Because TEA are in your cart, we suggest BISCUITS. "
        "Support: 0.200, Confidence: 0.500, Lift: 1.25."
    )


# ---------------------------------------------------------------------------
# rank_candidates() helper
# ---------------------------------------------------------------------------


def test_rank_candidates_empty_returns_empty():
    assert rank_candidates([], 5) == []


def test_rank_candidates_ranks_and_explains():
    candidates = [
        make_candidate("A", lift=1.0),
        make_candidate("B", lift=2.0),
    ]

    suggestions = rank_candidates(candidates, 1)

    assert [suggestion["product"] for suggestion in suggestions] == ["B"]
    assert suggestions[0]["rank"] == 1
    assert suggestions[0]["explanation"] == (
        "Because TEA are in your cart, we suggest B. "
        "Support: 0.100, Confidence: 0.500, Lift: 2.00."
    )


def test_rank_candidates_accepts_match_rules_output():
    candidates = match_rules(["TEA"], [make_tea_rule()])

    suggestions = rank_candidates(candidates)

    assert [suggestion["product"] for suggestion in suggestions] == ["BISCUITS"]
    assert suggestions[0]["rule_id"] == "R-TEA-BISCUIT"


@pytest.mark.parametrize("bad_k", [0, -1, 1.5, True, "3"])
def test_rank_candidates_rejects_bad_k(bad_k):
    with pytest.raises(ValueError, match="k must be a positive integer"):
        rank_candidates([], k=bad_k)


def test_rank_candidates_rejects_single_mapping():
    with pytest.raises(ValueError, match="iterable"):
        rank_candidates(make_candidate(), 5)


@pytest.mark.parametrize("bad_candidate", ["not a mapping", None, 7])
def test_rank_candidates_rejects_non_mapping_candidate(bad_candidate):
    with pytest.raises(ValueError, match=r"candidates\[0\] must be a mapping"):
        rank_candidates([bad_candidate], 5)


def test_rank_candidates_requires_product():
    candidate = make_candidate()
    del candidate["product"]

    with pytest.raises(ValueError, match="product"):
        rank_candidates([candidate], 5)


def test_rank_candidates_requires_product_in_consequent():
    candidate = make_candidate("BISCUITS", consequent=["CAKE"])

    with pytest.raises(ValueError, match="consequent"):
        rank_candidates([candidate], 5)


def test_rank_candidates_validates_rule_metrics():
    candidate = make_candidate(lift=-1)

    with pytest.raises(ValueError, match="lift"):
        rank_candidates([candidate], 5)


def test_rank_candidates_does_not_mutate_candidates():
    candidate = make_candidate()
    original = {
        key: list(value) if isinstance(value, list) else value
        for key, value in candidate.items()
    }

    rank_candidates([candidate], 5)

    assert candidate == original


def test_rank_candidates_is_independent_of_input_order():
    first = make_candidate("A", rule_id="R-A", lift=2.0)
    second = make_candidate("B", rule_id="R-B", lift=2.0)

    forward = rank_candidates([first, second], 5)
    backward = rank_candidates([second, first], 5)

    assert forward == backward


# ---------------------------------------------------------------------------
# K4: popularity fallback
# ---------------------------------------------------------------------------


def test_recommend_falls_back_to_popular_products_when_no_rule_matches():
    result = recommend(
        ["NO_MATCH"],
        [make_tea_rule()],
        popularity={"MILK": 40, "BREAD": 35, "TEA": 20},
        k=2,
    )

    assert result["fallback_used"] is True
    assert result["explanation_template"] == EXPLANATION_TEMPLATE
    assert [suggestion["product"] for suggestion in result["suggestions"]] == [
        "MILK",
        "BREAD",
    ]
    assert [suggestion["rank"] for suggestion in result["suggestions"]] == [1, 2]
    assert result["suggestions"][0] == {
        "product": "MILK",
        "rank": 1,
        "rule_id": "",
        "antecedent": [],
        "consequent": ["MILK"],
        "support": 0.0,
        "confidence": 0.0,
        "lift": 0.0,
        "explanation": "Popular item: MILK.",
    }


def test_recommend_falls_back_on_empty_cart():
    result = recommend([], [], popularity={"MILK": 40})

    assert result["fallback_used"] is True
    assert [suggestion["product"] for suggestion in result["suggestions"]] == [
        "MILK"
    ]


def test_fallback_orders_by_popularity_desc_then_product_asc():
    result = recommend([], [], popularity={"B": 10, "C": 20, "A": 10})

    assert [suggestion["product"] for suggestion in result["suggestions"]] == [
        "C",
        "A",
        "B",
    ]


def test_fallback_excludes_cart_items():
    result = recommend(
        ["MILK"],
        [],
        popularity={"MILK": 100, "BREAD": 50, "CAKE": 10},
    )

    assert [suggestion["product"] for suggestion in result["suggestions"]] == [
        "BREAD",
        "CAKE",
    ]


def test_fallback_truncates_to_k_and_assigns_ranks():
    result = recommend([], [], popularity={"A": 3, "B": 2, "C": 1}, k=2)

    assert [suggestion["product"] for suggestion in result["suggestions"]] == [
        "A",
        "B",
    ]
    assert [suggestion["rank"] for suggestion in result["suggestions"]] == [1, 2]


def test_fallback_returns_all_eligible_products_when_k_is_larger():
    result = recommend([], [], popularity={"A": 3, "B": 2}, k=10)

    assert [suggestion["product"] for suggestion in result["suggestions"]] == [
        "A",
        "B",
    ]
    assert [suggestion["rank"] for suggestion in result["suggestions"]] == [1, 2]


def test_fallback_includes_zero_score_products():
    result = recommend([], [], popularity={"A": 1, "B": 0})

    assert [suggestion["product"] for suggestion in result["suggestions"]] == [
        "A",
        "B",
    ]


def test_fallback_with_none_popularity_is_empty_but_flagged():
    result = recommend([], [], popularity=None)

    assert result == {
        "suggestions": [],
        "fallback_used": True,
        "explanation_template": EXPLANATION_TEMPLATE,
    }


def test_fallback_with_empty_popularity_is_empty_but_flagged():
    result = recommend([], [], popularity={})

    assert result == {
        "suggestions": [],
        "fallback_used": True,
        "explanation_template": EXPLANATION_TEMPLATE,
    }


def test_fallback_with_every_popular_product_in_cart_is_empty_but_flagged():
    result = recommend(["MILK"], [], popularity={"MILK": 10})

    assert result["suggestions"] == []
    assert result["fallback_used"] is True


def test_fallback_is_used_when_matching_rule_only_suggests_cart_items():
    result = recommend(
        ["TEA", "BISCUITS"],
        [make_tea_rule()],
        popularity={"MILK": 5},
    )

    assert result["fallback_used"] is True
    assert [suggestion["product"] for suggestion in result["suggestions"]] == [
        "MILK"
    ]


def test_fallback_suggestions_carry_neutral_rule_fields():
    result = recommend([], [], popularity={"MILK": 40})

    suggestion = result["suggestions"][0]
    assert suggestion["rule_id"] == ""
    assert suggestion["antecedent"] == []
    assert suggestion["consequent"] == ["MILK"]
    assert suggestion["support"] == 0.0
    assert suggestion["confidence"] == 0.0
    assert suggestion["lift"] == 0.0


def test_fallback_does_not_mutate_popularity():
    popularity = {"MILK": 40, "BREAD": 35}

    recommend([], [], popularity=popularity)

    assert popularity == {"MILK": 40, "BREAD": 35}


def test_fallback_still_validates_k():
    with pytest.raises(ValueError, match="k must be a positive integer"):
        recommend([], [], popularity={"MILK": 40}, k=0)


def test_fallback_still_validates_popularity():
    with pytest.raises(ValueError, match="popularity"):
        recommend([], [], popularity={"MILK": -1})


# ---------------------------------------------------------------------------
# recommend() interface
# ---------------------------------------------------------------------------


def test_recommend_validates_cart_before_ranking():
    with pytest.raises(ValueError, match="cart_items"):
        recommend("TEA", [make_tea_rule()])


def test_recommend_validates_rules_before_ranking():
    bad = make_tea_rule()
    del bad["lift"]
    with pytest.raises(ValueError, match="lift"):
        recommend(["TEA"], [bad])


@pytest.mark.parametrize("bad_k", [0, -1, 1.5, True, "3"])
def test_recommend_rejects_bad_k(bad_k):
    with pytest.raises(ValueError, match="k must be a positive integer"):
        recommend(["TEA"], [make_tea_rule()], k=bad_k)


def test_recommend_rejects_bad_popularity():
    with pytest.raises(ValueError, match="popularity"):
        recommend(["TEA"], [make_tea_rule()], popularity={"TEA": -1})


# ---------------------------------------------------------------------------
# K8: rule-fixture unit tests for end-to-end recommender logic
# ---------------------------------------------------------------------------


def test_match_rules_returns_raw_duplicates_for_same_product_from_different_rules():
    """K2 returns one candidate per matching rule; K3 resolves duplicates later."""
    rules = [
        make_rule("R-A", ["TEA"], ["BISCUITS"], lift=2.0),
        make_rule("R-B", ["TEA"], ["BISCUITS"], lift=3.0),
    ]

    candidates = match_rules(["TEA"], rules)

    # Both candidates are present (raw); dedup happens in rank_candidates.
    assert [candidate["rule_id"] for candidate in candidates] == ["R-A", "R-B"]
    assert [candidate["product"] for candidate in candidates] == [
        "BISCUITS",
        "BISCUITS",
    ]


def test_recommend_resolves_duplicate_product_across_different_antecedents():
    """Two different rules suggest BISCUITS; keep the best by lift."""
    rules = [
        make_rule("R-LOW", ["TEA"], ["BISCUITS"], lift=2.0, confidence=0.9),
        make_rule("R-HIGH", ["MILK"], ["BISCUITS"], lift=3.0, confidence=0.1),
    ]

    result = recommend(["TEA", "MILK"], rules)

    assert len(result["suggestions"]) == 1
    suggestion = result["suggestions"][0]
    assert suggestion["product"] == "BISCUITS"
    assert suggestion["rule_id"] == "R-HIGH"
    assert suggestion["lift"] == 3.0


def test_recommend_deduplicates_then_ranks_overlapping_consequents():
    """Two rules share a consequent product; dedup keeps best, then rank."""
    rules = [
        make_rule("R-ONE", ["TEA"], ["BISCUITS", "MILK"], lift=2.0),
        make_rule("R-TWO", ["TEA"], ["MILK", "CAKE"], lift=3.0),
    ]

    result = recommend(["TEA"], rules)

    # MILK appears in both rules; K3 keeps the best rule (R-TWO, lift 3.0).
    products = [suggestion["product"] for suggestion in result["suggestions"]]
    assert products.count("MILK") == 1
    assert set(products) == {"BISCUITS", "MILK", "CAKE"}

    milks = [s for s in result["suggestions"] if s["product"] == "MILK"][0]
    assert milks["rule_id"] == "R-TWO"
    assert milks["lift"] == 3.0

    # Ranking: MILK (lift 3) first, then BISCUITS/CAKE (lift 2) by product asc.
    assert [suggestion["rank"] for suggestion in result["suggestions"]] == [
        1,
        2,
        3,
    ]


def test_recommend_no_match_no_popularity_returns_empty_flagged():
    """Non-empty cart, no matching rule, no popularity data → empty + fallback."""
    result = recommend(
        ["UNKNOWN"],
        [make_tea_rule()],
        popularity=None,
    )

    assert result["fallback_used"] is True
    assert result["suggestions"] == []
    assert result["explanation_template"] == EXPLANATION_TEMPLATE


def test_recommend_empty_rules_no_popularity_returns_empty_flagged():
    """Empty rule set, empty cart, no popularity → empty + fallback."""
    result = recommend([], [], popularity=None)

    assert result["fallback_used"] is True
    assert result["suggestions"] == []


def test_recommend_rule_match_takes_precedence_over_popularity():
    """When a rule matches, popularity scores are not used as suggestions."""
    rules = [make_rule("R-TEA-BISCUIT", ["TEA"], ["BISCUITS"], lift=2.0)]

    result = recommend(
        ["TEA"],
        rules,
        popularity={"MILK": 1000, "BREAD": 999},
    )

    assert result["fallback_used"] is False
    assert [suggestion["product"] for suggestion in result["suggestions"]] == [
        "BISCUITS"
    ]


def test_recommend_k_larger_than_deduped_candidates():
    """More rules than k after dedup: truncated; k larger than all: all returned."""
    rules = [
        make_rule("R-ONE", ["TEA"], ["ONE"], lift=5.0),
        make_rule("R-TWO", ["TEA"], ["TWO"], lift=4.0),
        make_rule("R-THREE", ["TEA"], ["ONE"], lift=3.0),  # dup of ONE, lower lift
    ]

    result = recommend(["TEA"], rules, k=10)

    # ONE deduped to R-ONE (lift 5). TWO (lift 4). Total 2 products.
    products = [suggestion["product"] for suggestion in result["suggestions"]]
    assert products == ["ONE", "TWO"]
    ranks = [suggestion["rank"] for suggestion in result["suggestions"]]
    assert ranks == [1, 2]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
