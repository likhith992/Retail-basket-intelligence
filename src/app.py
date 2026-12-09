"""
Streamlit Interface — App Scaffold (S1)
=========================================
Basic Streamlit layout, file uploader shell, column-mapping controls and
sidebar mining thresholds. The five dashboard tabs are placeholders here;
their contents are built in S2 (Explore), S3 (Rules), S4 (Time Compare),
S5 (Recommend) and S6 (Evaluation), and wired to the backend in S7.

Owned by: S B Adhya (4JK24CS103) — Interface & Documentation

Run from the repository root:
    streamlit run src/app.py
or equivalently:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import hashlib
import io
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

# Make ``from src.…`` imports work whether Streamlit launches this file as
# ``src/app.py`` or the root ``streamlit_app.py`` shim imports it.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
import streamlit as st

from src.data_loading import REQUIRED_COLUMNS, map_columns
from src.mining import (
    DEFAULT_MAX_LEN,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MIN_LIFT,
    DEFAULT_MIN_SUPPORT,
)

#: Bundled demonstration dataset (UCI Online Retail), if present locally.
BUNDLED_DATASET = _REPO_ROOT / "data" / "Online Retail.xlsx"

#: Standard columns shown in the mapping UI, in display order:
#: (standard name, label, required?)
MAPPING_FIELDS: tuple[tuple[str, str, bool], ...] = (
    ("InvoiceNo", "InvoiceNo — invoice ID", True),
    ("StockCode", "StockCode — product code", True),
    ("Description", "Description — product name", False),
    ("Quantity", "Quantity", True),
    ("InvoiceDate", "InvoiceDate — transaction date", True),
    ("UnitPrice", "UnitPrice — price per unit", True),
    ("CustomerID", "CustomerID", False),
    ("Country", "Country", False),
)

#: Placeholder option for "this standard column is not mapped".
NOT_MAPPED = "— not mapped —"

#: Header aliases recognised when suggesting a mapping for an uploaded file.
#: Keys are standard column names; matching is case/punctuation-insensitive.
_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "InvoiceNo": ("invoice number", "invoice no", "invoice", "order id",
                  "order no", "order number", "transaction id"),
    "StockCode": ("stock code", "product code", "product id", "product",
                  "sku", "item code", "item id", "item"),
    "Description": ("product description", "item description",
                    "product name", "item name", "name", "title"),
    "Quantity": ("qty", "units", "unit count", "count"),
    "UnitPrice": ("unit price", "price", "unit cost", "cost"),
    "InvoiceDate": ("invoice date", "date", "order date",
                    "transaction date", "datetime", "timestamp", "time"),
    "CustomerID": ("customer id", "customer", "customer code"),
    "Country": ("nation",),
}


# ---------------------------------------------------------------------------
# Pure helpers (no Streamlit calls — unit-testable, see tests/test_app.py)
# ---------------------------------------------------------------------------

def _normalize_header(name: Any) -> str:
    """Lower-case a header and strip everything but letters/digits."""
    return re.sub(r"[^a-z0-9]", "", str(name).strip().lower())


def suggest_mapping(columns: Iterable[Any]) -> dict[str, Optional[str]]:
    """
    Suggest a standard-column mapping for a file's headers.

    Exact (normalised) header matches win first; common aliases
    (``SKU`` → ``StockCode``, ``Qty`` → ``Quantity`` …) fill the rest.
    A file column is claimed by at most one standard column.

    Returns a dict mapping every standard column in ``MAPPING_FIELDS``
    to the suggested file column, or ``None`` when nothing matches.
    """
    headers = [str(col) for col in columns]
    by_normalized: dict[str, str] = {}
    for header in headers:
        by_normalized.setdefault(_normalize_header(header), header)

    suggestion: dict[str, Optional[str]] = {name: None for name, _, _ in MAPPING_FIELDS}
    claimed: set[str] = set()

    # Pass 1: exact normalised matches (e.g. the UCI headers themselves).
    for standard, _, _ in MAPPING_FIELDS:
        match = by_normalized.get(_normalize_header(standard))
        if match is not None and match not in claimed:
            suggestion[standard] = match
            claimed.add(match)

    # Pass 2: aliases for anything still unmapped.
    for standard, _, _ in MAPPING_FIELDS:
        if suggestion[standard] is not None:
            continue
        for alias in _COLUMN_ALIASES.get(standard, ()):
            match = by_normalized.get(_normalize_header(alias))
            if match is not None and match not in claimed:
                suggestion[standard] = match
                claimed.add(match)
                break

    return suggestion


def validate_mapping(mapping: dict[str, Optional[str]]) -> list[str]:
    """
    Validate a standard → file-column mapping.

    Returns human-readable error messages (empty list = valid): every
    required column must be mapped, and no file column may be mapped to
    two standard columns at once.
    """
    errors: list[str] = []

    for standard in REQUIRED_COLUMNS:
        if not mapping.get(standard):
            errors.append(f"Required column not mapped: {standard}")

    by_column: dict[str, list[str]] = {}
    for standard, column in mapping.items():
        if column:
            by_column.setdefault(column, []).append(standard)
    for column, standards in by_column.items():
        if len(standards) > 1:
            errors.append(
                f"Column '{column}' is mapped to more than one standard "
                f"column: {', '.join(standards)}"
            )

    return errors


def read_transaction_file(source: Any, suffix: str) -> pd.DataFrame:
    """
    Read an uploaded/bundled retail file (CSV or Excel) into a DataFrame.

    ``source`` may be a path, raw bytes, or a file-like object such as a
    Streamlit ``UploadedFile``. Raises ``ValueError`` for unsupported types.
    """
    suffix = suffix.lower().lstrip(".")
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(bytes(source))
    if suffix == "csv":
        return pd.read_csv(source, encoding="latin-1")
    if suffix in ("xlsx", "xls"):
        return pd.read_excel(source)
    raise ValueError(
        f"Unsupported file extension: .{suffix}. "
        "Supported formats: .csv, .xlsx, .xls"
    )


# ---------------------------------------------------------------------------
# Cached loaders (upload/bundled bytes are re-read on every rerun otherwise)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _read_bytes_cached(data: bytes, suffix: str) -> pd.DataFrame:
    return read_transaction_file(data, suffix)


@st.cache_data(show_spinner=False)
def _load_bundled_cached(path: str) -> pd.DataFrame:
    return read_transaction_file(path, Path(path).suffix)


# ---------------------------------------------------------------------------
# Sidebar: data source + mining thresholds
# ---------------------------------------------------------------------------

def render_sidebar_data_source() -> tuple[Optional[pd.DataFrame], Optional[str]]:
    """Sidebar file uploader (+ optional bundled UCI dataset)."""
    st.sidebar.header("Data")

    uploaded = st.sidebar.file_uploader(
        "Upload retail CSV/Excel",
        type=["csv", "xlsx", "xls"],
        help="Any retail transaction file with invoice, product, date, "
             "quantity and price columns. You will map its headers next.",
    )

    use_bundled = False
    if BUNDLED_DATASET.exists():
        use_bundled = st.sidebar.checkbox(
            "Use bundled UCI Online Retail dataset",
            value=False,
            help=f"Loads {BUNDLED_DATASET.relative_to(_REPO_ROOT)} as the data source.",
        )

    try:
        if uploaded is not None:
            suffix = Path(uploaded.name).suffix
            return _read_bytes_cached(uploaded.getvalue(), suffix), uploaded.name
        if use_bundled:
            return _load_bundled_cached(str(BUNDLED_DATASET)), BUNDLED_DATASET.name
    except Exception as exc:  # surfaced in the UI, never a bare traceback
        st.sidebar.error(f"Could not read that file: {exc}")
        return None, None

    return None, None


def render_sidebar_thresholds() -> dict[str, Any]:
    """Sidebar mining-threshold sliders; persisted to ``session_state``."""
    st.sidebar.header("Mining Thresholds")

    min_support = st.sidebar.slider(
        "Min Support",
        min_value=0.001, max_value=0.5, step=0.001,
        value=float(DEFAULT_MIN_SUPPORT), format="%.3f",
        key="thr_min_support",
        help="Minimum share of baskets an itemset must appear in (Apriori).",
    )
    min_confidence = st.sidebar.slider(
        "Min Confidence",
        min_value=0.05, max_value=1.0, step=0.05,
        value=float(DEFAULT_MIN_CONFIDENCE), format="%.2f",
        key="thr_min_confidence",
        help="Minimum confidence for a rule A → B to be kept.",
    )
    min_lift = st.sidebar.slider(
        "Min Lift",
        min_value=0.1, max_value=10.0, step=0.1,
        value=float(DEFAULT_MIN_LIFT), format="%.1f",
        key="thr_min_lift",
        help="Minimum lift. Lift > 1 means the items co-occur more than chance.",
    )
    max_len = st.sidebar.number_input(
        "Max itemset length",
        min_value=2, max_value=5, step=1,
        value=int(DEFAULT_MAX_LEN),
        key="thr_max_len",
        help="Longest itemset mined (antecedent + consequent items).",
    )

    thresholds = {
        "min_support": float(min_support),
        "min_confidence": float(min_confidence),
        "min_lift": float(min_lift),
        "max_len": int(max_len),
    }
    st.session_state["thresholds"] = thresholds
    st.sidebar.caption(
        f"Mining will use support ≥ {thresholds['min_support']:.3f}, "
        f"confidence ≥ {thresholds['min_confidence']:.2f}, "
        f"lift ≥ {thresholds['min_lift']:.1f}, max_len = {thresholds['max_len']}."
    )
    return thresholds


# ---------------------------------------------------------------------------
# Main panel: preview + column mapping
# ---------------------------------------------------------------------------

def render_column_mapping(raw_df: pd.DataFrame, source_name: str) -> None:
    """Preview the raw file and collect/apply the column mapping."""
    st.subheader("Column mapping")
    st.write(
        "Tell the app which of your file's columns are the invoice, product, "
        "date, quantity and price. Standard UCI headers are detected "
        "automatically; fix anything that looks wrong."
    )

    with st.expander("Raw file preview (first 10 rows)"):
        st.dataframe(raw_df.head(10))

    suggestions = suggest_mapping(raw_df.columns)
    options = [NOT_MAPPED, *raw_df.columns.astype(str).tolist()]
    source_key = hashlib.md5(
        (source_name + "|" + ",".join(map(str, raw_df.columns))).encode()
    ).hexdigest()[:8]

    mapping: dict[str, Optional[str]] = {}
    columns = st.columns(2)
    for index, (standard, label, required) in enumerate(MAPPING_FIELDS):
        suffix = "" if required else " (optional)"
        default = suggestions[standard] or NOT_MAPPED
        with columns[index % 2]:
            selected = st.selectbox(
                f"{label}{suffix}",
                options,
                index=options.index(default),
                key=f"map_{source_key}_{standard}",
            )
        mapping[standard] = None if selected == NOT_MAPPED else selected

    errors = validate_mapping(mapping)
    for error in errors:
        st.error(error)

    if st.button("Apply column mapping", disabled=bool(errors)):
        chosen = {std: col for std, col in mapping.items() if col}
        try:
            mapped_df = map_columns(raw_df, chosen)
        except ValueError as exc:
            st.error(f"Mapping rejected: {exc}")
        else:
            st.session_state["column_mapping"] = chosen
            st.session_state["mapped_df"] = mapped_df
            st.session_state["data_source_name"] = source_name
            st.success(
                f"Mapped {len(mapped_df):,} rows × {mapped_df.shape[1]} columns. "
                "Cleaning and mining tabs build on this in S2–S7."
            )

    mapped_df = st.session_state.get("mapped_df")
    if mapped_df is not None and st.session_state.get("data_source_name") == source_name:
        st.caption(
            f"Currently mapped: {len(mapped_df):,} rows, "
            f"columns {', '.join(mapped_df.columns)}."
        )


# ---------------------------------------------------------------------------
# Tabs (scaffold placeholders — contents land in S2–S6)
# ---------------------------------------------------------------------------

_TAB_PLACEHOLDERS = (
    ("Explore", "Top products, basket size distribution, sales over time — coming in S2 from cleaned data."),
    ("Rules", "Association rules with support, confidence, and lift metrics — coming in S3."),
    ("Time Compare", "Rule lifecycle labels: stable, emerging, fading, seasonal — coming in S4."),
    ("Recommend", "Cart recommendations with plain-language explanations — coming in S5."),
    ("Evaluation", "Hit-rate @ K vs most-popular baseline — coming in S6."),
)


def render_tabs(has_mapped_data: bool, mapped_rows: int = 0) -> None:
    tabs = st.tabs([name for name, _ in _TAB_PLACEHOLDERS])
    for tab, (name, message) in zip(tabs, _TAB_PLACEHOLDERS):
        with tab:
            st.header(name)
            st.info(message)
            if has_mapped_data and name == "Explore":
                st.success(f"Mapped data ready ({mapped_rows:,} rows) — Explore charts are built in S2.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="Retail Basket Intelligence", layout="wide")

    raw_df, source_name = render_sidebar_data_source()
    render_sidebar_thresholds()

    st.title("Retail Basket Intelligence")
    st.subheader("Time-Aware Market Basket Analysis & Explainable Cart Recommendations")
    st.caption(
        "BCS586 mini project · AJ Institute of Engineering & Technology, Mangaluru · "
        "Demonstration dataset: UCI Online Retail"
    )

    mapped_df = st.session_state.get("mapped_df")
    if raw_df is None:
        st.session_state.pop("mapped_df", None)
        mapped_df = None
        st.info(
            "Upload a retail CSV/Excel file in the sidebar "
            "(or tick “Use bundled UCI Online Retail dataset”) to get started."
        )
    else:
        st.session_state["raw_df"] = raw_df
        metric_rows, metric_cols, metric_source = st.columns(3)
        metric_rows.metric("Rows in file", f"{len(raw_df):,}")
        metric_cols.metric("Columns in file", f"{raw_df.shape[1]:,}")
        metric_source.metric("Source", source_name or "")
        render_column_mapping(raw_df, source_name or "")
        mapped_df = st.session_state.get("mapped_df")

    render_tabs(
        has_mapped_data=mapped_df is not None,
        mapped_rows=len(mapped_df) if mapped_df is not None else 0,
    )


if __name__ == "__main__":
    main()
