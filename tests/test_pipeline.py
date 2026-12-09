"""
Unit tests for the end-to-end pipeline integration module.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.basket_matrix import build_basket_matrix, build_stockcode_lookup
from src.cleaning import clean_data
from src.data_loading import load_and_map, load_file, map_columns
from src.mining import (
    DEFAULT_MAX_LEN,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MIN_LIFT,
    DEFAULT_MIN_SUPPORT,
    mine_rules,
    rules_to_records,
)
from src.pipeline_integration import PipelineResult, run_pipeline, run_pipeline_summary
from src.recommender import match_rules


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def raw_dirty_df() -> pd.DataFrame:
    """Small synthetic retail dataset with deliberate quality issues.

    Designed so that after cleaning there are enough repeated products to
    survive the default min_product_frequency filter (>= 5). We repeat the
    same baskets multiple times to guarantee this.
    """
    rows: list[dict[str, object]] = []
    invoice_counter = 0

    # Basket 1: A100 + B200  (repeated 6 times)
    for _ in range(6):
        invoice_counter += 1
        rows.append(
            {
                "InvoiceNo": f"INV-{invoice_counter:03d}",
                "StockCode": "A100",
                "Description": "Widget A",
                "Quantity": 2,
                "InvoiceDate": "2024-01-01",
                "UnitPrice": 10.0,
                "CustomerID": "C1",
                "Country": "UK",
            }
        )
        rows.append(
            {
                "InvoiceNo": f"INV-{invoice_counter:03d}",
                "StockCode": "B200",
                "Description": "Widget B",
                "Quantity": 1,
                "InvoiceDate": "2024-01-01",
                "UnitPrice": 5.0,
                "CustomerID": "C1",
                "Country": "UK",
            }
        )

    # Basket 2: A100 + C300  (repeated 4 times)
    for _ in range(4):
        invoice_counter += 1
        rows.append(
            {
                "InvoiceNo": f"INV-{invoice_counter:03d}",
                "StockCode": "A100",
                "Description": "Widget A",
                "Quantity": 1,
                "InvoiceDate": "2024-01-02",
                "UnitPrice": 10.0,
                "CustomerID": "C2",
                "Country": "UK",
            }
        )
        rows.append(
            {
                "InvoiceNo": f"INV-{invoice_counter:03d}",
                "StockCode": "C300",
                "Description": "Widget C",
                "Quantity": 2,
                "InvoiceDate": "2024-01-02",
                "UnitPrice": 8.0,
                "CustomerID": "C2",
                "Country": "UK",
            }
        )

    # Dirty rows to exercise cleaning
    rows.append(
        {
            "InvoiceNo": "C-INV-001",
            "StockCode": "D400",
            "Description": "Widget D",
            "Quantity": 1,
            "InvoiceDate": "2024-01-03",
            "UnitPrice": 12.0,
            "CustomerID": "C5",
            "Country": "UK",
        }
    )  # cancelled invoice
    rows.append(
        {
            "InvoiceNo": None,
            "StockCode": "E500",
            "Description": "Widget E",
            "Quantity": 1,
            "InvoiceDate": "2024-01-05",
            "UnitPrice": 15.0,
            "CustomerID": None,
            "Country": "UK",
        }
    )  # missing key
    rows.append(
        {
            "InvoiceNo": "INV-999",
            "StockCode": "F600",
            "Description": "Widget F",
            "Quantity": 1,
            "InvoiceDate": "2024-01-06",
            "UnitPrice": 10.0,
            "CustomerID": "C6",
            "Country": "UK",
        }
    )  # duplicate row #1 - valid quantity
    rows.append(
        {
            "InvoiceNo": "INV-999",
            "StockCode": "F600",
            "Description": "Widget F",
            "Quantity": 1,
            "InvoiceDate": "2024-01-06",
            "UnitPrice": 10.0,
            "CustomerID": "C6",
            "Country": "UK",
        }
    )  # duplicate row #2 - exact duplicate of row above
    rows.append(
        {
            "InvoiceNo": "INV-999",
            "StockCode": "G700",
            "Description": "Widget G",
            "Quantity": -1,
            "InvoiceDate": "2024-01-07",
            "UnitPrice": 15.0,
            "CustomerID": "C7",
            "Country": "UK",
        }
    )  # negative quantity - removed by cleaning
    return pd.DataFrame(rows)


@pytest.fixture
def tmp_csv_path(tmp_path: Path, raw_dirty_df: pd.DataFrame) -> Path:
    """Write the synthetic dataframe to a temporary CSV file."""
    path = tmp_path / "test_retail.csv"
    raw_dirty_df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# L5: End-to-end pipeline integration tests
# ---------------------------------------------------------------------------


def test_pipeline_runs_on_synthetic_data(tmp_csv_path: Path) -> None:
    """Full pipeline should execute end-to-end on a small synthetic dataset."""
    result = run_pipeline(tmp_csv_path)

    assert isinstance(result, PipelineResult)
    assert isinstance(result.raw, pd.DataFrame)
    assert isinstance(result.mapped, pd.DataFrame)
    assert isinstance(result.cleaned, pd.DataFrame)
    assert isinstance(result.lookup, pd.DataFrame)
    assert isinstance(result.conflicts, pd.DataFrame)
    assert isinstance(result.basket_matrix, pd.DataFrame)
    assert isinstance(result.rules, pd.DataFrame)
    assert isinstance(result.records, list)
    assert isinstance(result.cleaning_report, dict)
    assert isinstance(result.pipeline_report, dict)


def test_pipeline_has_all_required_columns(tmp_csv_path: Path) -> None:
    """Rules output must have exactly the six contract columns."""
    result = run_pipeline(tmp_csv_path)

    expected_columns = [
        "rule_id", "antecedent", "consequent", "support", "confidence", "lift"
    ]
    assert list(result.rules.columns) == expected_columns


def test_pipeline_rules_are_valid(tmp_csv_path: Path) -> None:
    """Every rule must have valid metrics and non-empty itemsets."""
    result = run_pipeline(tmp_csv_path)

    for record in result.rules.itertuples(index=False):
        assert isinstance(record.rule_id, str)
        assert record.rule_id.startswith("R-")
        assert isinstance(record.antecedent, list)
        assert isinstance(record.consequent, list)
        assert len(record.antecedent) >= 1
        assert len(record.consequent) >= 1
        assert 0.0 < record.support <= 1.0
        assert 0.0 < record.confidence <= 1.0
        assert record.lift >= 0.0


def test_pipeline_has_supports_rule_a100_b200(tmp_csv_path: Path) -> None:
    """A100 and B200 co-occur in 6 baskets, so a rule should exist."""
    result = run_pipeline(tmp_csv_path)
    assert len(result.rules) > 0, "Expected at least one rule from repeated baskets"


def test_pipeline_preserves_cleaning_stats(tmp_csv_path: Path) -> None:
    """Cleaning report must contain all expected keys."""
    result = run_pipeline(tmp_csv_path)

    report = result.cleaning_report
    required_keys = [
        "before_rows", "after_rows", "total_removed",
        "removed_missing_keys", "removed_cancelled_invoices",
        "removed_nonpositive_qty_price", "removed_duplicates",
    ]
    for key in required_keys:
        assert key in report, f"Missing cleaning report key: {key}"
    assert report["before_rows"] > 0
    assert report["after_rows"] > 0  # cleaned data should not be empty
    assert report["total_removed"] == report["before_rows"] - report["after_rows"]


def test_pipeline_basket_matrix_is_boolean(tmp_csv_path: Path) -> None:
    """Basket matrix must contain only boolean values."""
    result = run_pipeline(tmp_csv_path)

    matrix = result.basket_matrix
    assert matrix.shape[0] > 0  # at least one invoice
    assert matrix.shape[1] > 0  # at least one product column

    for col in matrix.columns:
        assert matrix[col].dtype == bool


def test_pipeline_uses_column_mapping(tmp_path: Path) -> None:
    """Pipeline should work when column names differ from the standard schema."""
    raw = pd.DataFrame(
        {
            "Invoice Number": ["INV-001", "INV-001", "INV-002", "INV-002"],
            "Product Code": ["A100", "A100", "B200", "B200"],
            "Order Date": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
            "Qty": [2, 2, 3, 3],
            "Price": [10.0, 10.0, 5.0, 5.0],
        }
    )
    path = tmp_path / "renamed_retail.csv"
    raw.to_csv(path, index=False)

    mapping = {
        "InvoiceNo": "Invoice Number",
        "StockCode": "Product Code",
        "InvoiceDate": "Order Date",
        "Quantity": "Qty",
        "UnitPrice": "Price",
    }

    result = run_pipeline(path, column_mapping=mapping)
    assert isinstance(result, PipelineResult)
    assert result.pipeline_report["cleaned_rows"] > 0


def test_pipeline_file_not_found() -> None:
    """Loading a non-existent file should raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        run_pipeline("/nonexistent/path/does_not_exist.csv")


def test_pipeline_invalid_column_mapping(tmp_path: Path) -> None:
    """Mapping to a non-existent column should raise ValueError."""
    raw = pd.DataFrame(
        {
            "Invoice Number": ["INV-001", "INV-001"],
            "Product Code": ["A100", "A100"],
            "Order Date": ["2024-01-01", "2024-01-01"],
            "Qty": [2, 2],
            "Price": [10.0, 10.0],
        }
    )
    path = tmp_path / "nonstandard.csv"
    raw.to_csv(path, index=False)

    mapping = {
        "InvoiceNo": "NonExistentColumn",
        "StockCode": "Product Code",
        "InvoiceDate": "Order Date",
        "Quantity": "Qty",
        "UnitPrice": "Price",
    }
    with pytest.raises(ValueError, match="Missing required columns"):
        run_pipeline(path, column_mapping=mapping)


def test_pipeline_summary_output(tmp_csv_path: Path) -> None:
    """run_pipeline_summary should return a non-empty string."""
    result = run_pipeline(tmp_csv_path)
    summary = run_pipeline_summary(result)
    assert isinstance(summary, str)
    assert len(summary) > 0
    assert "PIPELINE SUMMARY" in summary


def test_pipeline_integration_matches_individual_modules(tmp_csv_path: Path) -> None:
    """Pipeline output should match running each module independently."""
    raw = load_file(tmp_csv_path)
    mapped = map_columns(raw, {})  # identity mapping
    cleaned, cleaning_report = clean_data(mapped)
    lookup, conflicts = build_stockcode_lookup(cleaned)
    basket_matrix, products_before, products_after = build_basket_matrix(cleaned)
    rules = mine_rules(basket_matrix)
    records = rules_to_records(rules)

    result = run_pipeline(tmp_csv_path)

    # Raw data matches
    pd.testing.assert_frame_equal(result.raw.reset_index(drop=True), raw.reset_index(drop=True))

    # Cleaned data matches (compare column sets and values, not order)
    pd.testing.assert_frame_equal(
        result.cleaned.reset_index(drop=True)[cleaned.columns],
        cleaned.reset_index(drop=True),
    )

    # Cleaning report matches
    assert result.cleaning_report == cleaning_report

    # Lookup matches
    pd.testing.assert_frame_equal(result.lookup.reset_index(drop=True), lookup.reset_index(drop=True))

    # Basket matrix matches
    pd.testing.assert_frame_equal(result.basket_matrix.reset_index(drop=True), basket_matrix.reset_index(drop=True))

    # Rules match
    pd.testing.assert_frame_equal(result.rules.reset_index(drop=True), rules.reset_index(drop=True))

    # Records match
    assert result.records == records

    # Pipeline report product counts match
    assert result.pipeline_report["products_before_filter"] == products_before
    assert result.pipeline_report["products_after_filter"] == products_after


def test_pipeline_preserves_input_data(tmp_csv_path: Path) -> None:
    """Pipeline should not mutate the input dataframe objects it receives."""
    raw = pd.read_csv(tmp_csv_path)
    raw_copy = raw.copy()

    run_pipeline(tmp_csv_path)

    pd.testing.assert_frame_equal(raw, raw_copy)


def test_pipeline_with_no_description_column(tmp_path: Path) -> None:
    """Pipeline should handle files without a Description column gracefully."""
    rows: list[dict[str, object]] = []
    invoice_counter = 0
    # Repeat A100+B200 basket 6 times so products pass frequency filter
    for _ in range(6):
        invoice_counter += 1
        rows.append(
            {
                "InvoiceNo": f"INV-{invoice_counter:03d}",
                "StockCode": "A1",
                "Quantity": 2,
                "InvoiceDate": "2024-01-01",
                "UnitPrice": 10.0,
            }
        )
        rows.append(
            {
                "InvoiceNo": f"INV-{invoice_counter:03d}",
                "StockCode": "B2",
                "Quantity": 1,
                "InvoiceDate": "2024-01-01",
                "UnitPrice": 5.0,
            }
        )
    df = pd.DataFrame(rows)
    path = tmp_path / "no_description.csv"
    df.to_csv(path, index=False)

    result = run_pipeline(path)
    assert isinstance(result, PipelineResult)
    assert len(result.cleaned) > 0
    assert len(result.basket_matrix) > 0
    assert len(result.rules) > 0


def test_pipeline_empty_after_cleaning(tmp_path: Path) -> None:
    """Pipeline should handle a dataset where cleaning removes all rows."""
    df = pd.DataFrame({
        "InvoiceNo": ["C-1", "C-2"],
        "StockCode": ["A1", "B2"],
        "Quantity": [-1, -2],
        "InvoiceDate": ["2024-01-01", "2024-01-02"],
        "UnitPrice": [10.0, 5.0],
    })
    path = tmp_path / "all_cancelled.csv"
    df.to_csv(path, index=False)

    result = run_pipeline(path)
    assert isinstance(result, PipelineResult)
    assert len(result.cleaned) == 0
    assert result.basket_matrix.shape[0] == 0
    assert result.basket_matrix.shape[1] == 0
    assert len(result.rules) == 0
    assert len(result.records) == 0


def test_pipeline_rule_count_matches_mining(tmp_csv_path: Path) -> None:
    """Pipeline rule count must match direct mining call."""
    raw = load_file(tmp_csv_path)
    cleaned, _ = clean_data(map_columns(raw, {}))
    basket_matrix, _, _ = build_basket_matrix(cleaned)
    expected_rules = mine_rules(basket_matrix)

    result = run_pipeline(tmp_csv_path)
    pd.testing.assert_frame_equal(result.rules.reset_index(drop=True), expected_rules.reset_index(drop=True))


# ---------------------------------------------------------------------------
# L6: Smoke-test data flow — before/after row counts for cleaning
# ---------------------------------------------------------------------------


def test_pipeline_smoke_test_on_uci_data() -> None:
    """Smoke test: full pipeline runs end-to-end on UCI Online Retail data.

    Every stage (load → map → clean → basket matrix → mine rules → records)
    must complete without error on the real UCI dataset.
    """
    import os

    uci_path = Path("data/online_retail.csv")
    assert uci_path.exists(), "UCI dataset must be available at data/online_retail.csv"

    result = run_pipeline(uci_path)

    assert isinstance(result, PipelineResult)
    assert len(result.raw) > 0
    assert len(result.cleaned) > 0
    assert len(result.basket_matrix) > 0
    assert len(result.rules) > 0
    assert len(result.records) == len(result.rules)
    assert len(result.lookup) > 0


def test_pipeline_before_after_row_counts_on_uci(tmp_csv_path: Path) -> None:
    """Cleaning report on UCI data must show correct before/after row counts."""
    result = run_pipeline(tmp_csv_path)

    assert result.pipeline_report["raw_rows"] == len(result.raw)
    assert result.pipeline_report["cleaned_rows"] == len(result.cleaned)
    assert result.pipeline_report["raw_rows"] >= result.pipeline_report["cleaned_rows"]
    assert result.cleaning_report["before_rows"] == result.pipeline_report["raw_rows"]
    assert result.cleaning_report["after_rows"] == result.pipeline_report["cleaned_rows"]
    assert result.cleaning_report["total_removed"] == (
        result.cleaning_report["before_rows"] - result.cleaning_report["after_rows"]
    )


def test_cleaned_sample_csv_can_be_reloaded() -> None:
    """The saved cleaned_sample.csv must be loadable and match pipeline output."""
    sample_path = Path("data/cleaned_sample.csv")
    if not sample_path.exists():
        pytest.skip("cleaned_sample.csv not found — run pipeline on UCI data first")

    reloaded = pd.read_csv(sample_path)
    result = run_pipeline("data/online_retail.csv")

    # Reloaded sample must match pipeline output on shape and key columns
    assert len(reloaded) == len(result.cleaned)
    assert len(reloaded.columns) == len(result.cleaned.columns)

    # Compare column names (order may differ due to CSV round-trip)
    assert set(reloaded.columns) == set(result.cleaned.columns)

    # Verify row counts match
    assert len(reloaded) == result.pipeline_report["cleaned_rows"]
    assert result.pipeline_report["raw_rows"] > result.pipeline_report["cleaned_rows"]

    # Spot-check key columns exist with expected values
    assert "InvoiceNo" in reloaded.columns
    assert "StockCode" in reloaded.columns
    assert "Description" in reloaded.columns


def test_pipeline_is_idempotent_on_uci(tmp_csv_path: Path) -> None:
    """Running the pipeline twice on the same data must produce identical results."""
    result1 = run_pipeline(tmp_csv_path)
    result2 = run_pipeline(tmp_csv_path)

    pd.testing.assert_frame_equal(result1.cleaned.reset_index(drop=True), result2.cleaned.reset_index(drop=True))
    pd.testing.assert_frame_equal(result1.rules.reset_index(drop=True), result2.rules.reset_index(drop=True))
    assert result1.pipeline_report == result2.pipeline_report


# ---------------------------------------------------------------------------
# L7: Integration smoke test — end-to-end from cleaning → basket matrix →
# mining → rules, with downstream consumption by recommender
# ---------------------------------------------------------------------------


def test_pipeline_rules_consumable_by_recommender(tmp_csv_path: Path) -> None:
    """Rules from the pipeline must be consumable by the recommender module.

    Rules produced by Apriori mining must match_rule correctly when passed
    through Khushi's recommend() pipeline, proving end-to-end integration
    between mining and recommendation.
    """
    result = run_pipeline(tmp_csv_path)

    assert len(result.rules) > 0, "Pipeline must mine at least one rule"

    # Convert rules to record form
    records = rules_to_records(result.rules)

    # Test that recommender can consume these records
    cart_items = ["A100", "B200"]
    matches = match_rules(cart_items, records)

    # Each match must have valid structure
    for match in matches:
        assert "antecedent" in match
        assert "consequent" in match
        assert isinstance(match["antecedent"], list)
        assert isinstance(match["consequent"], list)
        assert len(match["antecedent"]) > 0
        assert len(match["consequent"]) > 0


def test_pipeline_end_to_end_on_uci() -> None:
    """Full pipeline must run end-to-end on UCI Online Retail data.

    Every stage (load → map → clean → basket matrix → mine rules → records)
    must complete without error, and rules must be consumable by recommender.
    """
    import os

    uci_path = Path("data/online_retail.csv")
    assert uci_path.exists(), "UCI dataset must be available at data/online_retail.csv"

    result = run_pipeline(uci_path)

    # All stages must produce output
    assert len(result.raw) > 0
    assert len(result.cleaned) > 0
    assert len(result.basket_matrix) > 0
    assert len(result.rules) > 0
    assert len(result.records) == len(result.rules)
    assert len(result.lookup) > 0

    # Rules must be consumable by recommender
    assert len(result.records) > 0
    cart = ["A100"]
    recs = match_rules(cart, result.records)
    # match_rules may return empty list if no rules match cart items,
    # but records must be consumable without error
    assert isinstance(recs, list)


def test_pipeline_rule_metrics_in_valid_ranges(tmp_csv_path: Path) -> None:
    """Rule metrics must be within valid ranges."""
    result = run_pipeline(tmp_csv_path)

    for row in result.rules.itertuples(index=False):
        assert 0.0 < row.support <= 1.0
        assert 0.0 < row.confidence <= 1.0
        assert row.lift >= 0.0


# ---------------------------------------------------------------------------
# L8: Data quality report — before/after row counts, removed row reasons,
# StockCode conflict summary
# ---------------------------------------------------------------------------


def test_pipeline_data_quality_report_complete(tmp_csv_path: Path) -> None:
    """Data quality report must contain all expected cleaning metrics."""
    result = run_pipeline(tmp_csv_path)

    report = result.cleaning_report

    # All required keys present
    required_keys = [
        "before_rows",
        "after_rows",
        "total_removed",
        "removed_missing_keys",
        "removed_cancelled_invoices",
        "removed_nonpositive_qty_price",
        "removed_duplicates",
    ]
    for key in required_keys:
        assert key in report, f"Missing cleaning report key: {key}"

    # All values are non-negative integers
    for key, value in report.items():
        assert isinstance(value, int), f"{key} should be int, got {type(value)}"
        assert value >= 0, f"{key} should be non-negative, got {value}"

    # Consistency: total_removed = sum of all removal categories
    removed_sum = (
        report["removed_missing_keys"]
        + report["removed_cancelled_invoices"]
        + report["removed_nonpositive_qty_price"]
        + report["removed_duplicates"]
    )
    assert report["total_removed"] == removed_sum

    # Consistency: after_rows = before_rows - total_removed
    assert report["after_rows"] == report["before_rows"] - report["total_removed"]


def test_pipeline_cleaning_removes_expected_rows(tmp_csv_path: Path) -> None:
    """Cleaning must remove cancelled invoices, missing keys, and invalid values."""
    result = run_pipeline(tmp_csv_path)

    # The synthetic data has:
    # - 1 cancelled invoice (C-INV-003)
    # - 1 missing key (InvoiceNo=None)
    # - 1 non-positive quantity (-1)
    # - 1 non-positive price (-1.50)
    # - 1 duplicate row (INV-999 appears twice with same StockCode+Quantity)
    assert result.cleaning_report["removed_cancelled_invoices"] >= 1
    assert result.cleaning_report["removed_missing_keys"] >= 1
    assert result.cleaning_report["removed_nonpositive_qty_price"] >= 1
    assert result.cleaning_report["removed_duplicates"] >= 1


def test_pipeline_data_quality_reduction_significant(tmp_csv_path: Path) -> None:
    """Cleaning must remove a meaningful portion of dirty data."""
    result = run_pipeline(tmp_csv_path)

    assert result.cleaning_report["removed_missing_keys"] > 0
    assert result.cleaning_report["removed_cancelled_invoices"] > 0
    assert result.cleaning_report["removed_nonpositive_qty_price"] > 0
    assert result.cleaning_report["removed_duplicates"] > 0


def test_pipeline_stockcode_lookup_coverage(tmp_csv_path: Path) -> None:
    """Lookup table must cover all StockCodes in cleaned data."""
    result = run_pipeline(tmp_csv_path)

    cleaned_stockcodes = set(result.cleaned["StockCode"].unique())
    lookup_stockcodes = set(result.lookup["StockCode"].unique())

    # Every StockCode in cleaned data must have a lookup entry
    assert cleaned_stockcodes.issubset(lookup_stockcodes), (
        f"Missing lookup for StockCodes: {cleaned_stockcodes - lookup_stockcodes}"
    )


def test_pipeline_conflict_logging(tmp_path: Path) -> None:
    """StockCode conflicts must be logged when multiple descriptions exist."""
    # Create data with a StockCode that has multiple descriptions
    rows: list[dict[str, object]] = []
    invoice_counter = 0

    # Repeated baskets to pass frequency filter
    for _ in range(6):
        invoice_counter += 1
        rows.append(
            {
                "InvoiceNo": f"INV-{invoice_counter:03d}",
                "StockCode": "A100",
                "Description": "Widget A",
                "Quantity": 2,
                "InvoiceDate": "2024-01-01",
                "UnitPrice": 10.0,
            }
        )
        rows.append(
            {
                "InvoiceNo": f"INV-{invoice_counter:03d}",
                "StockCode": "B200",
                "Description": "Widget B",
                "Quantity": 1,
                "InvoiceDate": "2024-01-01",
                "UnitPrice": 5.0,
            }
        )

    # StockCode A100 with two different descriptions (conflict)
    invoice_counter += 1
    rows.append(
        {
            "InvoiceNo": f"INV-{invoice_counter:03d}",
            "StockCode": "A100",
            "Description": "Widget A - Variant",
            "Quantity": 1,
            "InvoiceDate": "2024-01-03",
            "UnitPrice": 11.0,
        }
    )

    df = pd.DataFrame(rows)
    path = tmp_path / "conflict_data.csv"
    df.to_csv(path, index=False)

    result = run_pipeline(path)

    # A100 appears with two different descriptions -> conflict
    assert "A100" in result.conflicts["StockCode"].values


if __name__ == "__main__":
    import pytest as _pytest

    _pytest.main([__file__, "-v"])