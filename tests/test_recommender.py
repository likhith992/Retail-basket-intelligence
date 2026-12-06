"""
Unit tests for the K1 recommender contract.

These tests cover the contract surface only: typed result shapes, validation
of carts / rules / popularity, and the fixed explanation template. Behaviour
tests for matching, ranking and fallback arrive with K2, K3 and K4.
"""

import math
import string

import pytest

from src.recommender import (
    DEFAULT_K,
    EXPLANATION_TEMPLATE,
    REQUIRED_RULE_FIELDS,
    RecommendationResult,
    Suggestion,
    normalize_cart,
    normalize_rule,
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
# recommend() interface
# ---------------------------------------------------------------------------


def test_recommend_is_deferred_to_k2_k3_k4():
    with pytest.raises(NotImplementedError, match="K2"):
        recommend(["TEA"], [make_tea_rule()])


def test_recommend_allows_empty_cart_and_empty_rules():
    with pytest.raises(NotImplementedError):
        recommend([], [])


def test_recommend_validates_cart_before_deferring():
    with pytest.raises(ValueError, match="cart_items"):
        recommend("TEA", [make_tea_rule()])


def test_recommend_validates_rules_before_deferring():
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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
