"""
Data Loading & Column Mapping Module
====================================
Handles CSV/Excel ingestion for the Retail Basket Intelligence project.
Defines the generic column-mapping schema that lets the tool work on any
retail transaction file (not just UCI Online Retail).

Owned by: Likhith M Shetty (4JK24CS063) — Data Preparation & Pipeline Foundation
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd


# Standard column names used throughout the pipeline
STANDARD_COLUMNS = {
    "invoice": "InvoiceNo",
    "product": "StockCode",
    "product_display": "Description",
    "quantity": "Quantity",
    "price": "UnitPrice",
    "date": "InvoiceDate",
    "customer": "CustomerID",
    "country": "Country",
}

# Required columns (must be present after mapping)
REQUIRED_COLUMNS = ["InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice"]

# Optional columns (nice to have but not required)
OPTIONAL_COLUMNS = ["Description", "CustomerID", "Country"]


def load_file(file_path: str | Path) -> pd.DataFrame:
    """
    Load a retail transaction file (CSV or Excel) into a DataFrame.

    Parameters
    ----------
    file_path : str or Path
        Path to the CSV or Excel file.

    Returns
    -------
    pd.DataFrame
        Raw DataFrame with original column names.

    Raises
    ------
    ValueError
        If the file extension is not supported.
    FileNotFoundError
        If the file does not exist.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(file_path, encoding="latin-1")
    elif suffix in (".xlsx", ".xls"):
        return pd.read_excel(file_path)
    else:
        raise ValueError(
            f"Unsupported file extension: {suffix}. "
            f"Supported formats: .csv, .xlsx, .xls"
        )


def map_columns(
    df: pd.DataFrame,
    mapping: dict[str, str],
) -> pd.DataFrame:
    """
    Map user-provided column names to the standard schema used by the pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame with original column names.
    mapping : dict[str, str]
        Dictionary mapping standard column names to the user's column names.
        Example: {"InvoiceNo": "Invoice Number", "StockCode": "Product Code"}

    Returns
    -------
    pd.DataFrame
        DataFrame with standard column names.

    Raises
    ------
    ValueError
        If any required column is missing from the mapping or not found in df.
    """
    # Build reverse mapping: user_column -> standard_column
    reverse_mapping = {v: k for k, v in mapping.items()}

    # Rename columns in the DataFrame
    df_mapped = df.rename(columns=reverse_mapping)

    # Check that all required columns are present
    missing = [col for col in REQUIRED_COLUMNS if col not in df_mapped.columns]
    if missing:
        raise ValueError(
            f"Missing required columns after mapping: {missing}. "
            f"Required columns: {REQUIRED_COLUMNS}"
        )

    # Select only the columns we care about (required + optional if present)
    cols_to_keep = [col for col in REQUIRED_COLUMNS + OPTIONAL_COLUMNS
                    if col in df_mapped.columns]
    df_mapped = df_mapped[cols_to_keep]

    return df_mapped


def inspect_data(df: pd.DataFrame) -> dict:
    """
    Inspect a DataFrame and return summary statistics useful for debugging
    and reporting data quality.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to inspect.

    Returns
    -------
    dict
        Dictionary with inspection results.
    """
    report = {
        "row_count": len(df),
        "column_count": len(df.columns),
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "missing_percentage": (df.isnull().mean() * 100).round(2).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
    }

    # Numeric column summaries
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if numeric_cols:
        report["numeric_summary"] = df[numeric_cols].describe().to_dict()

    return report


def print_inspection_report(report: dict) -> None:
    """Pretty-print the data inspection report."""
    print("=" * 60)
    print("DATA INSPECTION REPORT")
    print("=" * 60)
    print(f"Rows: {report['row_count']:,}")
    print(f"Columns: {report['column_count']}")
    print(f"Duplicate rows: {report['duplicate_rows']:,}")
    print()
    print("Column Names:")
    for col in report["columns"]:
        print(f"  - {col}")
    print()
    print("Data Types:")
    for col, dtype in report["dtypes"].items():
        print(f"  - {col}: {dtype}")
    print()
    print("Missing Values:")
    for col in report["columns"]:
        missing = report["missing_values"][col]
        pct = report["missing_percentage"][col]
        print(f"  - {col}: {missing:,} ({pct}%)")
    print()
    if "numeric_summary" in report:
        print("Numeric Summary:")
        print(report["numeric_summary"])
    print("=" * 60)


def load_and_map(
    file_path: str | Path,
    mapping: Optional[dict[str, str]] = None,
) -> pd.DataFrame:
    """
    Convenience function: load a file and apply column mapping in one step.

    If no mapping is provided, assumes the file already uses standard
    column names (e.g., UCI Online Retail).

    Parameters
    ----------
    file_path : str or Path
        Path to the CSV or Excel file.
    mapping : dict[str, str], optional
        Column mapping dictionary. If None, assumes standard names.

    Returns
    -------
    pd.DataFrame
        Mapped DataFrame with standard column names.
    """
    df = load_file(file_path)

    if mapping is not None:
        df = map_columns(df, mapping)

    return df


if __name__ == "__main__":
    # Quick self-test: load UCI dataset and inspect
    import sys

    file_path = "data/online_retail.csv"
    if len(sys.argv) > 1:
        file_path = sys.argv[1]

    try:
        df = load_and_map(file_path)
        report = inspect_data(df)
        print_inspection_report(report)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)