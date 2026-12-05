"""
Basket Matrix & StockCode Lookup Module
=======================================
Builds the StockCode → Description lookup table with conflict logging,
and constructs the Boolean invoice × product basket matrix.

Owned by: Likhith M Shetty (4JK24CS063) — Data Preparation & Pipeline Foundation
"""

from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd


def build_stockcode_lookup(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build a StockCode → Description lookup table from cleaned transaction data.

    Groups by StockCode and collects unique Descriptions. StockCodes with a
    single unique Description go into the lookup table; StockCodes with
    multiple unique Descriptions are flagged as conflicts.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned transaction data with 'StockCode' and 'Description' columns.

    Returns
    -------
    lookup_df : pd.DataFrame
        Columns: [StockCode, Description] — one row per StockCode, no conflicts.
    conflicts_df : pd.DataFrame
        Columns: [StockCode, Description, count] — StockCodes with multiple
        unique descriptions, showing each description and its frequency.
    """
    # Group by StockCode and aggregate unique descriptions with counts
    grouped = (
        df.groupby(["StockCode", "Description"])
        .size()
        .reset_index(name="count")
    )

    # Count unique descriptions per StockCode
    unique_desc_per_code = (
        grouped.groupby("StockCode")["Description"]
        .nunique()
        .reset_index(name="unique_desc_count")
    )

    # StockCodes with exactly one unique description → clean lookup
    single_desc_codes = unique_desc_per_code[
        unique_desc_per_code["unique_desc_count"] == 1
    ]["StockCode"]

    lookup_df = (
        grouped[grouped["StockCode"].isin(single_desc_codes)]
        .drop(columns=["count"])
        .sort_values("StockCode")
        .reset_index(drop=True)
    )

    # StockCodes with multiple unique descriptions → conflicts
    conflict_codes = unique_desc_per_code[
        unique_desc_per_code["unique_desc_count"] > 1
    ]["StockCode"]

    conflicts_df = (
        grouped[grouped["StockCode"].isin(conflict_codes)]
        .sort_values(["StockCode", "count"], ascending=[True, False])
        .reset_index(drop=True)
    )

    return lookup_df, conflicts_df


def get_canonical_description(
    lookup_df: pd.DataFrame,
    conflicts_df: pd.DataFrame,
    stockcode: str,
) -> str:
    """
    Get the canonical Description for a StockCode.

    If the StockCode is in the lookup table, returns its Description.
    If it's in the conflicts table, returns the most frequent Description.
    If not found, returns the StockCode itself.

    Parameters
    ----------
    lookup_df : pd.DataFrame
        Clean lookup table from build_stockcode_lookup().
    conflicts_df : pd.DataFrame
        Conflict log from build_stockcode_lookup().
    stockcode : str
        The StockCode to look up.

    Returns
    -------
    str
        The canonical Description for the StockCode.
    """
    # Check clean lookup first
    match = lookup_df[lookup_df["StockCode"] == stockcode]
    if not match.empty:
        return match.iloc[0]["Description"]

    # Check conflicts — return most frequent description
    conflict_match = conflicts_df[conflicts_df["StockCode"] == stockcode]
    if not conflict_match.empty:
        return conflict_match.iloc[0]["Description"]

    return stockcode


def build_basket_matrix(
    df: pd.DataFrame,
    min_product_frequency: int = 5,
) -> Tuple[pd.DataFrame, int, int]:
    """
    Build a Boolean invoice × product basket matrix.

    One row per invoice, one Boolean column per product (StockCode).
    Products below min_product_frequency are filtered out to save memory.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned transaction data with 'InvoiceNo' and 'StockCode' columns.
    min_product_frequency : int
        Minimum number of baskets a product must appear in to be included.
        Default is 5.

    Returns
    -------
    basket_matrix : pd.DataFrame
        Boolean DataFrame with InvoiceNo as index and StockCodes as columns.
    products_before_filter : int
        Number of unique products before filtering.
    products_after_filter : int
        Number of unique products after filtering.
    """
    products_before_filter = df["StockCode"].nunique()

    # Filter products below minimum frequency
    product_counts = df["StockCode"].value_counts()
    frequent_products = product_counts[
        product_counts >= min_product_frequency
    ].index.tolist()

    df_filtered = df[df["StockCode"].isin(frequent_products)].copy()
    products_after_filter = len(frequent_products)

    # Create Boolean basket matrix: one row per invoice, one column per product
    basket_matrix = (
        df_filtered.groupby(["InvoiceNo", "StockCode"])
        .size()
        .unstack(fill_value=0)
        .astype(bool)
    )

    # Ensure index name is preserved
    basket_matrix.index.name = "InvoiceNo"

    return basket_matrix, products_before_filter, products_after_filter


if __name__ == "__main__":
    # Quick self-test
    import sys

    sys.path.insert(0, ".")
    from src.cleaning import clean_data
    import pandas as pd

    df = pd.read_csv("data/online_retail.csv")
    cleaned, _ = clean_data(df)

    lookup, conflicts = build_stockcode_lookup(cleaned)
    print(f"Lookup entries: {len(lookup):,}")
    print(f"Conflict entries: {len(conflicts):,}")

    basket, before, after = build_basket_matrix(cleaned)
    print(f"Products before filter: {before:,}")
    print(f"Products after filter: {after:,}")
    print(f"Basket matrix shape: {basket.shape}")