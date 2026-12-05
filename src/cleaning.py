"""
Data Cleaning Module
====================
Cleans retail transaction data by removing invalid rows, cancelled invoices,
non-positive quantities/prices, and duplicates.

Owned by: Likhith M Shetty (4JK24CS063) — Data Preparation & Pipeline Foundation
"""

from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd


# Required columns that must not be missing
REQUIRED_COLUMNS = ["InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice"]


def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Clean retail transaction data.

    Steps:
        1. Drop rows with missing required keys (InvoiceNo, StockCode,
           InvoiceDate, Quantity, UnitPrice).
        2. Drop cancelled invoices (InvoiceNo starting with "C").
        3. Drop rows with non-positive quantity or unit price.
        4. Drop duplicate rows.

    Parameters
    ----------
    df : pd.DataFrame
        Raw retail transaction data.

    Returns
    -------
    cleaned_df : pd.DataFrame
        Cleaned DataFrame with valid rows only.
    cleaning_report : dict[str, int]
        Dictionary with row counts before/after each cleaning step.
    """
    report: Dict[str, int] = {}

    # Step 0: Count rows before cleaning
    report["before_rows"] = len(df)

    # Step 1: Drop rows with missing required keys
    before_missing = len(df)
    df = df.dropna(subset=REQUIRED_COLUMNS)
    report["removed_missing_keys"] = before_missing - len(df)

    # Step 2: Drop cancelled invoices (InvoiceNo starts with "C")
    before_cancelled = len(df)
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C", na=False)]
    report["removed_cancelled_invoices"] = before_cancelled - len(df)

    # Step 3: Drop rows with non-positive quantity or unit price
    before_nonpositive = len(df)
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    report["removed_nonpositive_qty_price"] = before_nonpositive - len(df)

    # Step 4: Drop duplicate rows
    before_duplicates = len(df)
    df = df.drop_duplicates()
    report["removed_duplicates"] = before_duplicates - len(df)

    # Step 5: Final count
    report["after_rows"] = len(df)
    report["total_removed"] = report["before_rows"] - report["after_rows"]

    return df.reset_index(drop=True), report


def get_cleaning_summary(report: Dict[str, int]) -> str:
    """
    Generate a human-readable summary of the cleaning report.

    Parameters
    ----------
    report : dict[str, int]
        Cleaning report from clean_data().

    Returns
    -------
    str
        Formatted summary string.
    """
    lines = [
        "=" * 50,
        "CLEANING SUMMARY",
        "=" * 50,
        f"Before cleaning: {report['before_rows']:,} rows",
        f"After cleaning:  {report['after_rows']:,} rows",
        f"Total removed:   {report['total_removed']:,} rows",
        "",
        "Removal breakdown:",
        f"  - Missing keys:        {report['removed_missing_keys']:,}",
        f"  - Cancelled invoices:  {report['removed_cancelled_invoices']:,}",
        f"  - Non-positive qty/pr: {report['removed_nonpositive_qty_price']:,}",
        f"  - Duplicate rows:      {report['removed_duplicates']:,}",
        "=" * 50,
    ]
    return "\n".join(lines)