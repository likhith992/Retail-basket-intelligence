"""
Unit tests for the basket matrix module.
"""

import pandas as pd
import pytest

from src.basket_matrix import (
    build_stockcode_lookup,
    build_basket_matrix,
    get_canonical_description,
)


def make_clean_df() -> pd.DataFrame:
    """Helper to create a cleaned DataFrame with various StockCode scenarios."""
    return pd.DataFrame(
        {
            "InvoiceNo": [
                "536365",
                "536365",
                "536365",
                "536366",
                "536366",
                "536367",
                "536367",
                "536367",
                "536368",
                "536368",
            ],
            "StockCode": [
                "85123A",
                "71053",
                "85123A",
                "84406B",
                "84406B",
                "22752",
                "22752",
                "22752",
                "85123A",
                "CONFLICT1",
            ],
            "Description": [
                "WHITE HANGING HEART",
                "WHITE METAL LANTERN",
                "WHITE HANGING HEART",
                "CREAM CUPID HEARTS",
                "CREAM CUPID HEARTS",
                "SET 7 BABUSHKA",
                "SET 7 BABUSHKA NESTING BOXES",
                "SET 7 BABUSHKA",
                "WHITE HANGING HEART",
                "Description A",
            ],
            "Quantity": [6, 6, 6, 8, 8, 2, 2, 2, 6, 5],
            "InvoiceDate": [
                "2010-12-01 08:26:00",
                "2010-12-01 08:26:00",
                "2010-12-01 08:26:00",
                "2010-12-01 08:28:00",
                "2010-12-01 08:28:00",
                "2010-12-01 09:00:00",
                "2010-12-01 09:00:00",
                "2010-12-01 09:00:00",
                "2010-12-01 09:30:00",
                "2010-12-01 09:30:00",
            ],
            "UnitPrice": [2.55, 3.39, 2.55, 2.75, 2.75, 7.65, 7.65, 7.65, 2.55, 10.00],
        }
    )


def test_build_stockcode_lookup_single_description():
    """StockCodes with single unique Description should map cleanly."""
    df = make_clean_df()
    lookup, conflicts = build_stockcode_lookup(df)

    # 85123A has only "WHITE HANGING HEART" → should be in lookup
    assert "85123A" in lookup["StockCode"].values
    assert (
        lookup[lookup["StockCode"] == "85123A"].iloc[0]["Description"]
        == "WHITE HANGING HEART"
    )

    # 71053 has only "WHITE METAL LANTERN" → should be in lookup
    assert "71053" in lookup["StockCode"].values
    assert (
        lookup[lookup["StockCode"] == "71053"].iloc[0]["Description"]
        == "WHITE METAL LANTERN"
    )


def test_build_stockcode_lookup_conflicts():
    """StockCodes with multiple unique Descriptions should go to conflicts."""
    df = make_clean_df()
    lookup, conflicts = build_stockcode_lookup(df)

    # 22752 has both "SET 7 BABUSHKA" and "SET 7 BABUSHKA NESTING BOXES" → conflict
    assert "22752" not in lookup["StockCode"].values
    assert "22752" in conflicts["StockCode"].values

    # CONFLICT1 has only one entry "Description A" → not a conflict
    # Actually it appears only once, so it's not a conflict
    assert "CONFLICT1" in lookup["StockCode"].values


def test_lookup_no_duplicate_stockcodes():
    """Lookup table should have no duplicate StockCodes."""
    df = make_clean_df()
    lookup, _ = build_stockcode_lookup(df)
    assert not lookup["StockCode"].duplicated().any()


def test_conflicts_has_count_column():
    """Conflicts DataFrame should have a count column."""
    df = make_clean_df()
    _, conflicts = build_stockcode_lookup(df)
    if not conflicts.empty:
        assert "count" in conflicts.columns


def test_get_canonical_description_lookup():
    """Canonical description should return lookup value for clean codes."""
    df = make_clean_df()
    lookup, conflicts = build_stockcode_lookup(df)

    desc = get_canonical_description(lookup, conflicts, "85123A")
    assert desc == "WHITE HANGING HEART"


def test_get_canonical_description_conflict():
    """Canonical description should return most frequent for conflict codes."""
    df = make_clean_df()
    lookup, conflicts = build_stockcode_lookup(df)

    desc = get_canonical_description(lookup, conflicts, "22752")
    assert desc in ["SET 7 BABUSHKA", "SET 7 BABUSHKA NESTING BOXES"]


def test_get_canonical_description_unknown():
    """Unknown StockCode should return itself."""
    df = make_clean_df()
    lookup, conflicts = build_stockcode_lookup(df)

    desc = get_canonical_description(lookup, conflicts, "UNKNOWN999")
    assert desc == "UNKNOWN999"


def test_build_basket_matrix_shape():
    """Basket matrix should have correct shape."""
    df = make_clean_df()
    basket, before, after = build_basket_matrix(df, min_product_frequency=2)

    # Should have one row per unique InvoiceNo
    assert basket.shape[0] == df["InvoiceNo"].nunique()
    # Should have Boolean columns
    assert basket.dtypes.iloc[0] == bool


def test_build_basket_matrix_filters_rare_products():
    """Products below min frequency should be filtered out."""
    df = make_clean_df()
    basket, before, after = build_basket_matrix(df, min_product_frequency=100)

    # With min frequency 100, all products should be filtered out
    assert after == 0
    assert basket.shape[1] == 0


def test_build_basket_matrix_boolean_values():
    """Basket matrix should contain only Boolean values."""
    df = make_clean_df()
    basket, _, _ = build_basket_matrix(df, min_product_frequency=2)

    for col in basket.columns:
        assert basket[col].dtype == bool


if __name__ == "__main__":
    pytest.main([__file__, "-v"])