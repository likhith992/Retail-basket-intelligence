"""
End-to-end pipeline integration
===============================

Connects the full Retail Basket Intelligence pipeline:

    upload → clean → basket matrix → mine rules → rule records

Owned by: Likhith M Shetty (4JK24CS063) — Data Preparation & Pipeline Foundation

Modules integrated:
- src.data_loading   (load_file, map_columns, load_and_map)
- src.cleaning       (clean_data)
- src.basket_matrix  (build_stockcode_lookup, build_basket_matrix)
- src.mining         (mine_rules, rules_to_records)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import pandas as pd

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


@dataclass
class PipelineResult:
    """Result of a full pipeline run.

    Attributes
    ----------
    raw : pandas.DataFrame
        Raw data as loaded from file (before column mapping).
    mapped : pandas.DataFrame
        Data after column mapping (standard column names).
    cleaned : pandas.DataFrame
        Data after cleaning (missing keys, cancelled invoices, etc. removed).
    lookup : pandas.DataFrame
        StockCode -> Description lookup (clean entries only).
    conflicts : pandas.DataFrame
        StockCode -> Description conflicts (multiple descriptions).
    basket_matrix : pandas.DataFrame
        Boolean invoice x product basket matrix.
    rules : pandas.DataFrame
        Mined association rules with columns rule_id, antecedent, consequent,
        support, confidence, lift.
    records : list[dict[str, Any]]
        Rules converted to record form for the recommender.
    cleaning_report : dict[str, int]
        Row counts before/after each cleaning step.
    pipeline_report : dict[str, int]
        Row counts at each pipeline stage.
    """

    raw: pd.DataFrame
    mapped: pd.DataFrame
    cleaned: pd.DataFrame
    lookup: pd.DataFrame
    conflicts: pd.DataFrame
    basket_matrix: pd.DataFrame
    rules: pd.DataFrame
    records: list[dict[str, Any]]
    cleaning_report: dict[str, int]
    pipeline_report: dict[str, int]


def run_pipeline(
    file_path: str | Path,
    *,
    column_mapping: Optional[dict[str, str]] = None,
    min_support: float = DEFAULT_MIN_SUPPORT,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    min_lift: float = DEFAULT_MIN_LIFT,
    max_len: int | None = DEFAULT_MAX_LEN,
    min_product_frequency: int = 5,
) -> PipelineResult:
    """
    Run the full Retail Basket Intelligence pipeline end-to-end.

    Stages:
        1. Load raw CSV/Excel file.
        2. Map columns to the standard schema (invoice, product, date, ...).
        3. Clean transactions (drop missing keys, cancelled invoices,
           non-positive qty/price, duplicates).
        4. Build StockCode -> Description lookup (with conflict logging).
        5. Build Boolean invoice x product basket matrix.
        6. Mine association rules (Apriori + association_rules).
        7. Convert rules to record form for the recommender.

    Parameters
    ----------
    file_path : str or Path
        Path to a CSV or Excel retail transaction file.
    column_mapping : dict[str, str] or None
        Mapping from standard column names to the file's column names.
        Example: {"InvoiceNo": "Invoice Number", "StockCode": "Product Code"}.
        If None, the file is assumed to already use standard column names
        (e.g., UCI Online Retail).
    min_support : float
        Minimum itemset support for Apriori (0 < min_support <= 1).
    min_confidence : float
        Minimum rule confidence (0 < min_confidence <= 1).
    min_lift : float
        Minimum rule lift (min_lift >= 0).
    max_len : int or None
        Maximum itemset length. None means no cap; otherwise >= 2.
    min_product_frequency : int
        Minimum number of baskets a product must appear in to be included
        in the basket matrix.

    Returns
    -------
    PipelineResult
        All intermediate and final results from the pipeline.

    Raises
    ------
    FileNotFoundError
        If the input file does not exist.
    ValueError
        If column mapping is incomplete, thresholds are invalid, or the
        basket matrix is not valid.
    """
    # Stage 1: Load raw data
    raw = load_file(file_path)

    # Stage 2: Column mapping
    if column_mapping is not None:
        mapped = map_columns(raw, column_mapping)
    else:
        # No mapping needed; assume standard columns already present
        mapped = raw.copy()

    # Stage 3: Cleaning
    cleaned, cleaning_report = clean_data(mapped)

    # Stage 4: StockCode -> Description lookup (with conflict logging)
    # Description is optional; if absent, build a trivial lookup from StockCode.
    if "Description" in cleaned.columns:
        lookup, conflicts = build_stockcode_lookup(cleaned)
    else:
        unique_codes = sorted(cleaned["StockCode"].unique())
        lookup = pd.DataFrame(
            {"StockCode": unique_codes, "Description": unique_codes}
        )
        conflicts = pd.DataFrame(
            columns=["StockCode", "Description", "count"]
        )

    # Stage 5: Boolean basket matrix
    basket_matrix, products_before, products_after = build_basket_matrix(
        cleaned, min_product_frequency=min_product_frequency
    )

    # Stage 6: Mine association rules
    rules = mine_rules(
        basket_matrix,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        max_len=max_len,
    )

    # Stage 7: Convert rules to record form for the recommender
    records = rules_to_records(rules)

    # Build pipeline report
    pipeline_report: dict[str, int] = {
        "raw_rows": len(raw),
        "mapped_rows": len(mapped),
        "cleaned_rows": len(cleaned),
        "products_before_filter": products_before,
        "products_after_filter": products_after,
        "baskets": len(basket_matrix),
        "products_in_matrix": basket_matrix.shape[1],
        "rules_mined": len(rules),
    }

    return PipelineResult(
        raw=raw,
        mapped=mapped,
        cleaned=cleaned,
        lookup=lookup,
        conflicts=conflicts,
        basket_matrix=basket_matrix,
        rules=rules,
        records=records,
        cleaning_report=cleaning_report,
        pipeline_report=pipeline_report,
    )


def run_pipeline_summary(result: PipelineResult) -> str:
    """Return a human-readable summary of a pipeline run."""
    lines = [
        "=" * 60,
        "RETAIL BASKET INTELLIGENCE — PIPELINE SUMMARY",
        "=" * 60,
        f"Raw rows loaded:       {result.pipeline_report['raw_rows']:,}",
        f"Rows after mapping:    {result.pipeline_report['mapped_rows']:,}",
        f"Rows after cleaning:   {result.pipeline_report['cleaned_rows']:,}",
        f"Products before filter:{result.pipeline_report['products_before_filter']:,}",
        f"Products after filter: {result.pipeline_report['products_after_filter']:,}",
        f"Baskets in matrix:     {result.pipeline_report['baskets']:,}",
        f"Products in matrix:    {result.pipeline_report['products_in_matrix']:,}",
        f"Rules mined:           {result.pipeline_report['rules_mined']:,}",
        "",
        "Cleaning breakdown:",
        f"  - Missing keys:        {result.cleaning_report.get('removed_missing_keys', 0):,}",
        f"  - Cancelled invoices:  {result.cleaning_report.get('removed_cancelled_invoices', 0):,}",
        f"  - Non-positive qty/pr: {result.cleaning_report.get('removed_nonpositive_qty_price', 0):,}",
        f"  - Duplicate rows:      {result.cleaning_report.get('removed_duplicates', 0):,}",
        "=" * 60,
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    file_path = "data/online_retail.csv"
    if len(sys.argv) > 1:
        file_path = sys.argv[1]

    try:
        result = run_pipeline(file_path)
        print(run_pipeline_summary(result))
        print(f"\nSample rules (top 5):")
        if not result.rules.empty:
            print(result.rules.head(5).to_string(index=False))
        else:
            print("  (no rules mined)")
    except Exception as e:
        print(f"Pipeline error: {e}")
        sys.exit(1)