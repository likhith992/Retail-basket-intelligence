"""
Unit tests for static Apriori mining (P2).

The Tea → Biscuits fixture comes from ``docs/rule_schema.md`` §9 and
``.planning/contracts/rule_schema.md``: 20 baskets, TEA in 4, BISCUITS in 5,
both in 2, so support = 0.10, confidence = 0.50, lift = 2.00.
"""

import pandas as pd
import pytest

from src.mining import (
    MINING_ALGORITHMS,
    REQUIRED_RULE_COLUMNS,
    empty_rules_frame,
    make_rule_id,
    mine_rules,
    mine_rules_fpgrowth,
    rules_to_records,
)
from src.recommender import validate_rules


def make_tea_biscuits_baskets() -> pd.DataFrame:
    """
    Build the reference Tea → Biscuits basket matrix.

    Baskets 1–2 contain TEA and BISCUITS; 3–4 TEA only; 5–7 BISCUITS only.
    Baskets 8–20 each get one unique filler product (support 0.05), which is
    below ``min_support=0.10`` and must never become a rule.
    """
    products = ["TEA", "BISCUITS"] + [f"FILLER-{i:02d}" for i in range(8, 21)]
    baskets = pd.DataFrame(
        False,
        index=[f"INV{i:02d}" for i in range(1, 21)],
        columns=products,
    )

    for invoice in ("INV01", "INV02"):
        baskets.loc[invoice, ["TEA", "BISCUITS"]] = True
    for invoice in ("INV03", "INV04"):
        baskets.loc[invoice, "TEA"] = True
    for invoice in ("INV05", "INV06", "INV07"):
        baskets.loc[invoice, "BISCUITS"] = True
    for offset, invoice in enumerate(baskets.index[7:], start=8):
        baskets.loc[invoice, f"FILLER-{offset:02d}"] = True

    return baskets


def make_multi_item_baskets() -> pd.DataFrame:
    """
    Baskets where A and B always occur together, always with C.

    Used to check that multi-item rule sides are emitted as sorted lists.
    """
    rows = []
    for _ in range(5):
        rows.append({"A": True, "B": True, "C": True, "D": False})
    for _ in range(5):
        rows.append({"A": False, "B": False, "C": False, "D": True})
    return pd.DataFrame(rows, index=[f"INV{i:02d}" for i in range(1, 11)])


def mine_fixture(**overrides):
    """Mine the Tea → Biscuits fixture with the P2 acceptance thresholds."""
    params = {"min_support": 0.10, "min_confidence": 0.50, "min_lift": 1.0}
    params.update(overrides)
    return mine_rules(make_tea_biscuits_baskets(), **params)


# ---------------------------------------------------------------------------
# Contract shape
# ---------------------------------------------------------------------------


def test_schema_columns_and_dtypes():
    """Output must have exactly the contract columns and float metrics."""
    rules = mine_fixture()

    assert list(rules.columns) == list(REQUIRED_RULE_COLUMNS)
    assert len(rules) == 1
    assert rules["support"].dtype == "float64"
    assert rules["confidence"].dtype == "float64"
    assert rules["lift"].dtype == "float64"


def test_tea_biscuits_fixture_metrics():
    """The acceptance fixture must produce 0.10 / 0.50 / 2.00 exactly."""
    rules = mine_fixture()

    assert len(rules) == 1
    rule = rules.iloc[0]
    assert rule["antecedent"] == ["TEA"]
    assert rule["consequent"] == ["BISCUITS"]
    assert rule["support"] == pytest.approx(0.10)
    assert rule["confidence"] == pytest.approx(0.50)
    assert rule["lift"] == pytest.approx(2.00)
    assert rule["rule_id"] == make_rule_id(["TEA"], ["BISCUITS"])
    assert rule["rule_id"] == "R-e09743758a61"


def test_sides_are_sorted_lists():
    """Every rule side must be a sorted list[str], never a frozenset."""
    rules = mine_rules(
        make_multi_item_baskets(),
        min_support=0.10,
        min_confidence=0.90,
        min_lift=1.0,
    )

    assert not rules.empty
    assert any(len(side) > 1 for side in rules["antecedent"])
    for side in list(rules["antecedent"]) + list(rules["consequent"]):
        assert isinstance(side, list)
        assert all(isinstance(item, str) for item in side)
        assert side == sorted(side)
        assert len(side) == len(set(side))


# ---------------------------------------------------------------------------
# Determinism and ordering
# ---------------------------------------------------------------------------


def test_rule_ids_unique_and_stable_across_runs():
    """Two identical runs must return identical, unique rule IDs."""
    first = mine_rules(
        make_multi_item_baskets(),
        min_support=0.10,
        min_confidence=0.50,
        min_lift=1.0,
    )
    second = mine_rules(
        make_multi_item_baskets(),
        min_support=0.10,
        min_confidence=0.50,
        min_lift=1.0,
    )

    assert first["rule_id"].is_unique
    assert first["rule_id"].tolist() == second["rule_id"].tolist()
    pd.testing.assert_frame_equal(first, second)


def test_rules_sorted_by_lift_then_confidence():
    """Both directions have lift 2.0; higher confidence must come first."""
    rules = mine_fixture(min_confidence=0.40)

    assert len(rules) == 2
    assert rules.iloc[0]["antecedent"] == ["TEA"]
    assert rules.iloc[0]["confidence"] == pytest.approx(0.50)
    assert rules.iloc[1]["antecedent"] == ["BISCUITS"]
    assert rules.iloc[1]["confidence"] == pytest.approx(0.40)
    assert rules.iloc[0]["lift"] >= rules.iloc[1]["lift"]


# ---------------------------------------------------------------------------
# Threshold filtering
# ---------------------------------------------------------------------------


def test_min_confidence_filter():
    """Tea → Biscuits has confidence 0.50, so 0.51 must remove it."""
    assert mine_fixture(min_confidence=0.51).empty
    assert len(mine_fixture(min_confidence=0.50)) == 1


def test_min_lift_filter():
    """Tea → Biscuits has lift 2.00."""
    assert mine_fixture(min_lift=2.01).empty
    assert len(mine_fixture(min_lift=1.99)) == 1


def test_no_frequent_itemsets_returns_empty_contract_frame():
    """min_support=1.0 leaves no item, which must be an empty frame."""
    rules = mine_fixture(min_support=1.0)

    pd.testing.assert_frame_equal(rules, empty_rules_frame())


# ---------------------------------------------------------------------------
# Empty and invalid input
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "baskets",
    [
        pd.DataFrame(),
        pd.DataFrame(columns=["TEA", "BISCUITS"]),
        pd.DataFrame(index=["INV01"]),
    ],
)
def test_empty_matrix_returns_empty_contract_frame(baskets):
    pd.testing.assert_frame_equal(mine_rules(baskets), empty_rules_frame())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_support": 0},
        {"min_support": -0.1},
        {"min_support": 1.1},
        {"min_confidence": 0},
        {"min_confidence": 1.1},
        {"min_lift": -1},
        {"max_len": 1},
        {"max_len": True},
    ],
)
def test_invalid_thresholds_raise(kwargs):
    with pytest.raises(ValueError):
        mine_rules(make_tea_biscuits_baskets(), **kwargs)


def test_non_boolean_values_are_rejected():
    """A counts matrix must not be silently treated as a basket matrix."""
    counts = pd.DataFrame({"A": [1, 2], "B": [0, 1]})
    with pytest.raises(ValueError, match="0/1"):
        mine_rules(counts)

    missing = pd.DataFrame({"A": [1.0, float("nan")], "B": [0.0, 1.0]})
    with pytest.raises(ValueError, match="missing"):
        mine_rules(missing)

    strings = pd.DataFrame({"A": ["yes", "no"], "B": ["no", "yes"]})
    with pytest.raises(ValueError, match="0/1"):
        mine_rules(strings)


def test_zero_one_integer_matrix_is_accepted():
    """0/1 integer input is a valid Boolean matrix and should be mined."""
    matrix = pd.DataFrame(
        {"A": [1, 1, 0], "B": [1, 1, 0], "C": [0, 1, 1]},
        index=["INV1", "INV2", "INV3"],
    )
    rules = mine_rules(matrix, min_support=0.5, min_confidence=0.5)

    assert isinstance(rules, pd.DataFrame)
    assert list(rules.columns) == list(REQUIRED_RULE_COLUMNS)


def test_input_matrix_is_not_mutated():
    baskets = make_tea_biscuits_baskets()
    original = baskets.copy(deep=True)

    mine_fixture()

    pd.testing.assert_frame_equal(baskets, original)


# ---------------------------------------------------------------------------
# P6: optional FP-Growth path
# ---------------------------------------------------------------------------


def test_mining_algorithms_constant():
    assert MINING_ALGORITHMS == ("apriori", "fpgrowth")


def test_fpgrowth_matches_apriori_on_fixture():
    """Both miners must return the same rule contract on the fixture."""
    params = {
        "min_support": 0.10,
        "min_confidence": 0.50,
        "min_lift": 1.0,
        "max_len": 3,
    }
    baskets = make_tea_biscuits_baskets()

    apriori_rules = mine_rules(baskets, **params)
    fpgrowth_rules = mine_rules_fpgrowth(baskets, **params)
    algorithm_rules = mine_rules(baskets, algorithm="fpgrowth", **params)

    pd.testing.assert_frame_equal(apriori_rules, fpgrowth_rules)
    pd.testing.assert_frame_equal(fpgrowth_rules, algorithm_rules)
    assert len(fpgrowth_rules) == 1
    assert fpgrowth_rules.iloc[0]["rule_id"] == "R-e09743758a61"


def test_fpgrowth_matches_apriori_on_multi_item_rules():
    """Multi-item sides, ordering and IDs must not depend on the miner."""
    params = {
        "min_support": 0.10,
        "min_confidence": 0.50,
        "min_lift": 1.0,
        "max_len": 3,
    }
    baskets = make_multi_item_baskets()

    apriori_rules = mine_rules(baskets, **params)
    fpgrowth_rules = mine_rules_fpgrowth(baskets, **params)

    pd.testing.assert_frame_equal(apriori_rules, fpgrowth_rules)
    assert not fpgrowth_rules.empty
    assert fpgrowth_rules["rule_id"].is_unique
    for side in (
        list(fpgrowth_rules["antecedent"]) + list(fpgrowth_rules["consequent"])
    ):
        assert isinstance(side, list)
        assert side == sorted(side)
        assert len(side) == len(set(side))


@pytest.mark.parametrize(
    "baskets",
    [
        pd.DataFrame(),
        pd.DataFrame(columns=["TEA", "BISCUITS"]),
        pd.DataFrame(index=["INV01"]),
    ],
)
def test_fpgrowth_empty_matrix_returns_empty_contract_frame(baskets):
    pd.testing.assert_frame_equal(
        mine_rules_fpgrowth(baskets), empty_rules_frame()
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_support": 0},
        {"min_support": 1.1},
        {"min_confidence": 0},
        {"min_confidence": 1.1},
        {"min_lift": -1},
        {"max_len": 1},
        {"max_len": True},
    ],
)
def test_fpgrowth_invalid_thresholds_raise(kwargs):
    with pytest.raises(ValueError):
        mine_rules_fpgrowth(make_tea_biscuits_baskets(), **kwargs)


@pytest.mark.parametrize("algorithm", ["eclat", "", None, 1])
def test_invalid_algorithm_raises(algorithm):
    with pytest.raises(ValueError, match="algorithm"):
        mine_rules(make_tea_biscuits_baskets(), algorithm=algorithm)


def test_fpgrowth_rejects_non_boolean_values():
    counts = pd.DataFrame({"A": [1, 2], "B": [0, 1]})
    with pytest.raises(ValueError, match="0/1"):
        mine_rules_fpgrowth(counts)

    missing = pd.DataFrame({"A": [1.0, float("nan")], "B": [0.0, 1.0]})
    with pytest.raises(ValueError, match="missing"):
        mine_rules_fpgrowth(missing)


def test_fpgrowth_input_matrix_is_not_mutated():
    baskets = make_tea_biscuits_baskets()
    original = baskets.copy(deep=True)

    mine_rules_fpgrowth(
        baskets,
        min_support=0.10,
        min_confidence=0.50,
        min_lift=1.0,
    )

    pd.testing.assert_frame_equal(baskets, original)


def test_fpgrowth_is_deterministic():
    params = {
        "min_support": 0.10,
        "min_confidence": 0.50,
        "min_lift": 1.0,
        "max_len": 3,
    }
    first = mine_rules_fpgrowth(make_multi_item_baskets(), **params)
    second = mine_rules_fpgrowth(make_multi_item_baskets(), **params)

    pd.testing.assert_frame_equal(first, second)


def test_fpgrowth_output_accepted_by_recommender_contract():
    rules = mine_rules_fpgrowth(
        make_tea_biscuits_baskets(),
        min_support=0.10,
        min_confidence=0.50,
        min_lift=1.0,
    )

    validated = validate_rules(rules_to_records(rules))

    assert len(validated) == 1
    assert validated[0]["antecedent"] == ["TEA"]
    assert validated[0]["consequent"] == ["BISCUITS"]
    assert validated[0]["rule_id"] == "R-e09743758a61"


# ---------------------------------------------------------------------------
# Contract hand-off to the recommender
# ---------------------------------------------------------------------------


def test_output_accepted_by_recommender_contract():
    """Khushi's K1 validation must accept the mined records unchanged."""
    rules = mine_fixture()
    records = rules_to_records(rules)

    validated = validate_rules(records)

    assert len(validated) == len(rules)
    assert validated[0]["antecedent"] == ["TEA"]
    assert validated[0]["consequent"] == ["BISCUITS"]
    assert validated[0]["rule_id"] == "R-e09743758a61"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
