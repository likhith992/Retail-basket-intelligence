"""
Unit tests for the cleaning module.
"""

import pandas as pd
import pytest

from src.cleaning import clean_data, get_cleaning_summary


def make_raw_df() -> pd.DataFrame:
    """Helper to create a raw DataFrame with various dirty rows."""
    return pd.DataFrame(
        {
            "InvoiceNo": ["536365", "536366", "C536367", None, "536368", "536369", "536365"],
            "StockCode": ["85123A", "71053", "84406B", "84029G", None, "22752", "85123A"],
            "Description": [
                "WHITE HANGING HEART",
                "WHITE METAL LANTERN",
                "CREAM CUPID HEARTS",
                "KNITTED UNION FLAG",
                "RED WOOLLY HOTTIE",
                "SET 7 BABUSHKA",
                "WHITE HANGING HEART",
            ],
            "Quantity": [6, 6, 8, 0, -3, 2, 6],
            "InvoiceDate": [
                "2010-12-01 08:26:00",
                "2010-12-01 08:28:00",
                "2010-12-01 09:00:00",
                "2010-12-01 09:30:00",
                "2010-12-01 10:00:00",
                "2010-12-01 10:15:00",
                "2010-12-01 08:26:00",
            ],
            "UnitPrice": [2.55, 3.39, 2.75, 5.00, 10.00, -1.50, 2.55],
            "CustomerID": [17850.0, 17850.0, None, 13047.0, 13048.0, 13049.0, 17850.0],
            "Country": [
                "United Kingdom",
                "United Kingdom",
                "United Kingdom",
                "United Kingdom",
                "United Kingdom",
                "United Kingdom",
                "United Kingdom",
            ],
        }
    )


def test_removes_missing_keys():
    """Rows with missing required keys should be dropped."""
    df = make_raw_df()
    cleaned, report = clean_data(df)

    # Row 3 (index 3) has missing InvoiceNo
    # Row 4 (index 4) has missing StockCode
    assert report["removed_missing_keys"] >= 2
    assert cleaned["InvoiceNo"].notna().all()
    assert cleaned["StockCode"].notna().all()


def test_removes_cancelled_invoices():
    """Rows where InvoiceNo starts with 'C' should be dropped."""
    df = make_raw_df()
    cleaned, report = clean_data(df)

    # Row 2 (index 2) has InvoiceNo starting with "C"
    assert report["removed_cancelled_invoices"] >= 1
    assert not cleaned["InvoiceNo"].astype(str).str.startswith("C").any()


def test_removes_nonpositive_quantity_and_price():
    """Rows with non-positive Quantity or UnitPrice should be dropped."""
    df = make_raw_df()
    cleaned, report = clean_data(df)

    # Row 5 has UnitPrice=-1.50 (rows with Quantity=0/-3 were already removed
    # as missing keys in step 1, so only row 5 remains for step 3)
    assert report["removed_nonpositive_qty_price"] >= 1
    assert (cleaned["Quantity"] > 0).all()
    assert (cleaned["UnitPrice"] > 0).all()


def test_removes_duplicates():
    """Duplicate rows should be dropped."""
    df = make_raw_df()
    cleaned, report = clean_data(df)

    # Row 0 and Row 6 are duplicates (same InvoiceNo, StockCode, etc.)
    assert report["removed_duplicates"] >= 1
    assert not cleaned.duplicated().any()


def test_before_after_counts():
    """Before and after row counts should be recorded correctly."""
    df = make_raw_df()
    cleaned, report = clean_data(df)

    assert report["before_rows"] == len(df)
    assert report["after_rows"] == len(cleaned)
    assert report["total_removed"] == report["before_rows"] - report["after_rows"]
    assert report["total_removed"] >= 0


def test_cleaning_summary_output():
    """get_cleaning_summary should return a non-empty string."""
    df = make_raw_df()
    _, report = clean_data(df)
    summary = get_cleaning_summary(report)

    assert isinstance(summary, str)
    assert len(summary) > 0
    assert "CLEANING SUMMARY" in summary


def test_cleaned_data_has_no_nulls_in_required_columns():
    """Cleaned data should not have nulls in any required column."""
    df = make_raw_df()
    cleaned, _ = clean_data(df)

    for col in ["InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice"]:
        assert cleaned[col].notna().all(), f"Column {col} has nulls after cleaning"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])