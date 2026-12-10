"""
Streamlit Interface — Fully Wired Dashboard (S1–S7)
=====================================================
Basic Streamlit layout, file uploader shell, column-mapping controls and
sidebar mining thresholds (S1). The Explore tab (S2) renders charts from
cleaned data, the Rules tab (S3) mines/displays association rules, the
Time Compare tab (S4) labels rule lifecycles across time windows, the
Recommend tab (S5) suggests products for a cart and the Evaluation tab
(S6) reports hit-rate @ K vs the popularity baseline.

S7 integration: ``main()`` cleans the mapped data once (cached) and shares
it with every tab via session state; changing the mapped data invalidates
all downstream results (see ``src/utils.py``). Heavy work is lazy — nothing
mines on load or on mapping; the sidebar **Mine** button and each tab's own
run button trigger it, and every expensive step is ``@st.cache_data``-cached.
The Time Compare tab can also load Pragathi's P7 precomputed UCI store
instead of mining live.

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
import time
from pathlib import Path
from typing import Any, Iterable, Optional

# Make ``from src.…`` imports work whether Streamlit launches this file as
# ``src/app.py`` or the root ``streamlit_app.py`` shim imports it.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
import plotly.express as px
import plotly.io as pio
import streamlit as st

# S8 dashboard polish: one consistent light chart theme across all tabs.
pio.templates.default = "plotly_white"

from src.basket_matrix import build_basket_matrix, build_stockcode_lookup
from src.cleaning import clean_data
from src.data_loading import REQUIRED_COLUMNS, map_columns
from src.evaluation import build_holdout, evaluate
from src.mining import (
    DEFAULT_MAX_LEN,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MIN_LIFT,
    DEFAULT_MIN_SUPPORT,
    empty_rules_frame,
    mine_rules,
    rules_to_records,
)
from src.recommender import DEFAULT_K as RECOMMENDER_DEFAULT_K
from src.recommender import recommend
from src.time_compare import (
    DEFAULT_MIN_BASKETS,
    DEFAULT_N_WINDOWS,
    DEFAULT_WINDOW_MIN_SUPPORT,
    label_rule_lifecycles,
    make_time_windows,
    match_rules_across_windows,
    mine_window_rules,
    DEFAULT_PRECOMPUTED_PATH,
    PrecomputedRuleStore,
    load_precomputed_store,
)
from src.utils import (
    build_pipeline_status,
    clear_downstream_state,
    params_changed,
    prune_session_cart,
    sync_cleaned_state,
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
# Explore-tab aggregates (S2) — pure helpers, no Streamlit/Plotly rendering
# ---------------------------------------------------------------------------

TOP_PRODUCTS_COLUMNS: tuple[str, ...] = (
    "StockCode", "Description", "label", "quantity_sold", "revenue", "baskets", "lines",
)

SALES_OVER_TIME_COLUMNS: tuple[str, ...] = ("date", "revenue", "invoices", "quantity")


def _display_label(stock_code: Any, description: Any) -> str:
    """Human label for a product: ``Description (StockCode)``, or just the code."""
    if description is not None and not (isinstance(description, float) and pd.isna(description)):
        text = str(description).strip()
        if text and text.lower() != "nan":
            return f"{text} ({stock_code})"
    return str(stock_code)


def top_products(df: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    """
    Top ``n`` products in cleaned data, ranked by total quantity sold.

    Ties break on revenue, then StockCode. ``Description`` is the first
    non-null description seen for the StockCode (``""`` when the data has
    no Description column); ``label`` is the chart-ready display name.
    Returns an empty frame with ``TOP_PRODUCTS_COLUMNS`` for empty input.
    """
    if df.empty or not {"InvoiceNo", "StockCode", "Quantity", "UnitPrice"} <= set(df.columns):
        return pd.DataFrame(columns=list(TOP_PRODUCTS_COLUMNS))

    work = df.assign(_revenue=df["Quantity"] * df["UnitPrice"])
    grouped = work.groupby("StockCode", sort=False)
    top = pd.DataFrame(
        {
            "quantity_sold": grouped["Quantity"].sum(),
            "revenue": grouped["_revenue"].sum(),
            "baskets": grouped["InvoiceNo"].nunique(),
            "lines": grouped.size(),
        }
    )
    if "Description" in work.columns:
        top["Description"] = grouped["Description"].agg(
            lambda s: s.dropna().iloc[0] if s.notna().any() else ""
        )
    else:
        top["Description"] = ""
    top = top.reset_index()
    top["label"] = [
        _display_label(code, desc)
        for code, desc in zip(top["StockCode"], top["Description"])
    ]
    top = top.sort_values(
        ["quantity_sold", "revenue", "StockCode"],
        ascending=[False, False, True],
    ).head(n)
    return top.loc[:, list(TOP_PRODUCTS_COLUMNS)].reset_index(drop=True)


def basket_sizes(df: pd.DataFrame) -> pd.Series:
    """Distinct products per invoice (one value per basket)."""
    if df.empty or not {"InvoiceNo", "StockCode"} <= set(df.columns):
        return pd.Series(dtype="int64", name="basket_size")
    return df.groupby("InvoiceNo")["StockCode"].nunique().rename("basket_size")


def sales_over_time(df: pd.DataFrame) -> pd.DataFrame:
    """
    Daily revenue/invoice/quantity totals from cleaned data.

    Rows whose InvoiceDate cannot be parsed are skipped for this view.
    Returns an empty frame with ``SALES_OVER_TIME_COLUMNS`` when there is
    nothing parseable.
    """
    if df.empty or not {"InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice"} <= set(df.columns):
        return pd.DataFrame(columns=list(SALES_OVER_TIME_COLUMNS))

    work = df.assign(
        _date=pd.to_datetime(df["InvoiceDate"], errors="coerce"),
        _revenue=df["Quantity"] * df["UnitPrice"],
    )
    work = work[work["_date"].notna()]
    if work.empty:
        return pd.DataFrame(columns=list(SALES_OVER_TIME_COLUMNS))

    grouped = work.groupby(work["_date"].dt.normalize(), sort=True)
    out = pd.DataFrame(
        {
            "revenue": grouped["_revenue"].sum(),
            "invoices": grouped["InvoiceNo"].nunique(),
            "quantity": grouped["Quantity"].sum(),
        }
    ).reset_index()
    out = out.rename(columns={"_date": "date"})
    return out.loc[:, list(SALES_OVER_TIME_COLUMNS)].reset_index(drop=True)


def date_bounds(df: pd.DataFrame) -> tuple[str, str]:
    """First/last parseable InvoiceDate as ISO dates, or ``("—", "—")``."""
    if df.empty or "InvoiceDate" not in df.columns:
        return "—", "—"
    dates = pd.to_datetime(df["InvoiceDate"], errors="coerce").dropna()
    if dates.empty:
        return "—", "—"
    return dates.min().strftime("%Y-%m-%d"), dates.max().strftime("%Y-%m-%d")


# Cached Explore aggregates (S7): the groupbys below otherwise recompute on
# every Streamlit rerun (slider moves, button clicks in any tab).
@st.cache_data(show_spinner=False)
def _top_products_cached(df: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    return top_products(df, n)


@st.cache_data(show_spinner=False)
def _basket_sizes_cached(df: pd.DataFrame) -> pd.Series:
    return basket_sizes(df)


@st.cache_data(show_spinner=False)
def _sales_over_time_cached(df: pd.DataFrame) -> pd.DataFrame:
    return sales_over_time(df)


# ---------------------------------------------------------------------------
# Explore-tab charts (S2) — Plotly figures from the aggregates above
# ---------------------------------------------------------------------------

def top_products_chart(top: pd.DataFrame):
    """Horizontal bar chart of quantity sold per top product."""
    # Ascending order so the largest bar lands on top of a horizontal chart.
    plot_df = top.sort_values("quantity_sold", ascending=True)
    fig = px.bar(
        plot_df,
        x="quantity_sold",
        y="label",
        orientation="h",
        labels={"quantity_sold": "Quantity sold", "label": "Product"},
        hover_data={"revenue": ":,.2f", "baskets": True, "lines": True, "label": False},
    )
    fig.update_layout(xaxis_title="Quantity sold", yaxis_title=None)
    return fig


def basket_size_chart(sizes: pd.Series):
    """Bar chart: how many invoices have each distinct-product count."""
    counts = sizes.value_counts().sort_index().rename_axis("basket_size").reset_index(name="invoices")
    fig = px.bar(
        counts,
        x="basket_size",
        y="invoices",
        labels={"basket_size": "Distinct products per invoice", "invoices": "Invoices"},
    )
    fig.update_layout(yaxis_title="Invoices")
    return fig


def sales_over_time_chart(sales: pd.DataFrame):
    """Line chart of daily revenue."""
    fig = px.line(
        sales,
        x="date",
        y="revenue",
        labels={"date": "Date", "revenue": "Revenue"},
        hover_data={"invoices": True, "quantity": True, "date": True, "revenue": ":,.2f"},
    )
    fig.update_layout(yaxis_title="Daily revenue", xaxis_title="Date")
    return fig


# ---------------------------------------------------------------------------
# Cached loaders (upload/bundled bytes are re-read on every rerun otherwise)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _read_bytes_cached(data: bytes, suffix: str) -> pd.DataFrame:
    return read_transaction_file(data, suffix)


@st.cache_data(show_spinner=False)
def _load_bundled_cached(path: str) -> pd.DataFrame:
    return read_transaction_file(path, Path(path).suffix)


@st.cache_data(show_spinner=False)
def _clean_cached(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean mapped data (cached — cleaning reruns on every interaction otherwise)."""
    return clean_data(df)


@st.cache_data(show_spinner=False)
def _load_precomputed_cached(path: str) -> PrecomputedRuleStore:
    """Read and validate the P7 JSON store once per process."""
    return load_precomputed_store(path)


def precomputed_rules_available(
    path: str | Path = DEFAULT_PRECOMPUTED_PATH,
) -> bool:
    """Return whether the P7 precomputed store exists."""
    return Path(path).is_file()


def load_precomputed_rules_for_ui(
    path: str | Path = DEFAULT_PRECOMPUTED_PATH,
) -> PrecomputedRuleStore:
    """
    Load the P7 store for the Time Compare tab (S4).

    This never mines: the JSON store already contains the windows,
    per-window rules and matched/labelled rules.
    """
    return _load_precomputed_cached(str(path))


@st.cache_data(show_spinner=False)
def _build_basket_cached(
    df: pd.DataFrame, min_product_frequency: int
) -> tuple[pd.DataFrame, int, int]:
    return build_basket_matrix(df, min_product_frequency=min_product_frequency)


@st.cache_data(show_spinner=False)
def _mine_cached(
    basket_matrix: pd.DataFrame,
    min_support: float,
    min_confidence: float,
    min_lift: float,
    max_len: Optional[int],
) -> pd.DataFrame:
    return mine_rules(
        basket_matrix,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        max_len=max_len,
    )


@st.cache_data(show_spinner=False)
def _windows_cached(df: pd.DataFrame, n_windows: int, min_baskets: int) -> pd.DataFrame:
    return make_time_windows(df, n_windows=n_windows, min_baskets=min_baskets)


@st.cache_data(show_spinner=False)
def _mine_windows_cached(
    df: pd.DataFrame,
    windows: pd.DataFrame,
    min_support: float,
    min_confidence: float,
    min_lift: float,
    max_len: Optional[int],
    min_product_frequency: int,
) -> pd.DataFrame:
    return mine_window_rules(
        df,
        windows,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        max_len=max_len,
        min_product_frequency=min_product_frequency,
    )


@st.cache_data(show_spinner=False)
def _match_cached(
    per_window_rules: pd.DataFrame, windows: pd.DataFrame
) -> pd.DataFrame:
    return match_rules_across_windows(per_window_rules, windows)


@st.cache_data(show_spinner=False)
def _label_cached(matched: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    return label_rule_lifecycles(matched, windows)


@st.cache_data(show_spinner=False)
def _build_holdout_cached(
    df: pd.DataFrame,
    train_fraction: float,
    min_support: float,
    min_confidence: float,
    min_lift: float,
    max_len: Optional[int],
    min_product_frequency: int,
    algorithm: str,
):
    return build_holdout(
        df,
        train_fraction=train_fraction,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        max_len=max_len,
        min_product_frequency=min_product_frequency,
        algorithm=algorithm,
    )


@st.cache_data(show_spinner=False)
def _evaluate_cached(holdout, k: int):
    """Hit-rate @ K + baseline for a holdout (cached — leave-one-out is slow)."""
    return evaluate(holdout, k=int(k))


# ---------------------------------------------------------------------------
# Rules-tab helpers (S3) — pure logic, no Streamlit rendering
# ---------------------------------------------------------------------------

#: Columns of the display-ready rules table.
DISPLAY_RULE_COLUMNS: tuple[str, ...] = (
    "Rule ID", "Antecedent", "Consequent", "Support", "Confidence", "Lift",
)


def build_label_map(df: pd.DataFrame) -> dict[str, str]:
    """
    StockCode → display Description map for rule labels.

    Uses Likhith's StockCode lookup (clean codes) and fills conflicted
    codes with their most frequent description. Returns ``{}`` when the
    data has no Description column — callers fall back to StockCodes.
    """
    if df.empty or "Description" not in df.columns or "StockCode" not in df.columns:
        return {}

    lookup_df, conflicts_df = build_stockcode_lookup(_stringify_stock_codes(df))
    labels = {
        str(code): str(desc)
        for code, desc in zip(lookup_df["StockCode"], lookup_df["Description"])
    }
    if not conflicts_df.empty:
        # L3 sorts conflicts by count descending per code, so the first
        # row per StockCode is its most frequent description.
        firsts = conflicts_df.drop_duplicates("StockCode", keep="first")
        for code, desc in zip(firsts["StockCode"], firsts["Description"]):
            labels.setdefault(str(code), str(desc))
    return labels


@st.cache_data(show_spinner=False)
def _label_map_cached(df: pd.DataFrame) -> dict[str, str]:
    """StockCode→Description map (cached — rebuilt on every rerun otherwise)."""
    return build_label_map(df)


def _format_itemset(items: Iterable[Any], labels: dict[str, str]) -> str:
    parts = []
    for code in items:
        code = str(code)
        desc = labels.get(code)
        parts.append(f"{desc} ({code})" if desc and desc != code else code)
    return ", ".join(parts)


def format_rules_for_display(
    rules: pd.DataFrame, labels: Optional[dict[str, str]] = None
) -> pd.DataFrame:
    """
    Display-ready rules table: itemsets as readable strings, metrics rounded.

    Row order is preserved (``mine_rules`` sorts by lift/confidence/support).
    Returns an empty frame with ``DISPLAY_RULE_COLUMNS`` for empty rules.
    """
    labels = labels or {}
    if rules.empty:
        return pd.DataFrame(columns=list(DISPLAY_RULE_COLUMNS))
    return pd.DataFrame(
        {
            "Rule ID": rules["rule_id"].astype(str),
            "Antecedent": [_format_itemset(a, labels) for a in rules["antecedent"]],
            "Consequent": [_format_itemset(c, labels) for c in rules["consequent"]],
            "Support": rules["support"].astype(float).round(4),
            "Confidence": rules["confidence"].astype(float).round(4),
            "Lift": rules["lift"].astype(float).round(4),
        }
    )


def _stringify_stock_codes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a copy with StockCode values normalised to strings.

    Excel-sourced files can yield numeric StockCodes (ints/floats) that
    ``mine_rules`` rightly rejects; product keys must be strings.
    Integral floats (``71053.0``) normalise to ``"71053"``, not
    ``"71053.0"``.
    """
    work = df.copy()

    def _code(value: Any) -> str:
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)

    work["StockCode"] = work["StockCode"].map(_code)
    return work


def mine_rules_for_ui(
    cleaned_df: pd.DataFrame,
    *,
    min_support: float,
    min_confidence: float,
    min_lift: float,
    max_len: Optional[int],
    min_product_frequency: int = 5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Build the basket matrix and mine static rules for the Rules tab.

    Returns the rule DataFrame from ``mine_rules`` plus an info dict
    (basket/product counts, parameters used, mining runtime in seconds)
    for display and staleness checks. Empty/filtered inputs yield the
    canonical empty rules frame instead of raising. StockCodes are
    normalised to strings first (see ``_stringify_stock_codes``).
    """
    if cleaned_df.empty or "StockCode" not in cleaned_df.columns:
        info = {
            "baskets": 0, "products_before": 0, "products_after": 0,
            "min_product_frequency": int(min_product_frequency),
            "min_support": float(min_support), "min_confidence": float(min_confidence),
            "min_lift": float(min_lift),
            "max_len": None if max_len is None else int(max_len),
            "runtime_s": 0.0,
        }
        return empty_rules_frame(), info

    basket_matrix, before, after = _build_basket_cached(
        _stringify_stock_codes(cleaned_df), int(min_product_frequency)
    )
    started = time.perf_counter()
    rules = _mine_cached(
        basket_matrix,
        float(min_support), float(min_confidence), float(min_lift),
        None if max_len is None else int(max_len),
    )
    info = {
        "baskets": int(basket_matrix.shape[0]),
        "products_before": int(before),
        "products_after": int(after),
        "min_product_frequency": int(min_product_frequency),
        "min_support": float(min_support),
        "min_confidence": float(min_confidence),
        "min_lift": float(min_lift),
        "max_len": None if max_len is None else int(max_len),
        "runtime_s": round(time.perf_counter() - started, 3),
    }
    return rules, info


# ---------------------------------------------------------------------------
# Time Compare helpers (S4) — pure logic, no Streamlit rendering
# ---------------------------------------------------------------------------

#: Lifecycle labels in display order (P5 definitions).
LIFECYCLE_ORDER: tuple[str, ...] = ("stable", "emerging", "fading", "seasonal")

#: Columns of the display-ready labeled-rules table.
DISPLAY_LABELED_COLUMNS: tuple[str, ...] = (
    "Rule ID", "Antecedent", "Consequent", "Lifecycle", "Appearances",
    "Windows present", "Mean support", "Mean confidence", "Mean lift", "Max lift",
)


def run_time_comparison(
    cleaned_df: pd.DataFrame,
    *,
    n_windows: int,
    min_baskets: int,
    min_support: float,
    min_confidence: float,
    min_lift: float,
    max_len: Optional[int],
    min_product_frequency: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Run the P3→P5 pipeline for the Time Compare tab.

    Windows → per-window mining → cross-window matching → lifecycle
    labelling, with StockCodes normalised via ``_stringify_stock_codes``.
    Returns ``(windows, labeled_rules, info)`` where ``info`` carries the
    parameters used, included/total window counts and runtime seconds.

    Raises ``ValueError`` for unusable input (e.g. missing/unparseable
    dates — P3 rejects the whole frame) for the caller to surface.
    When no window meets ``min_baskets``, mining is necessarily empty and
    the labelled frame is returned empty rather than raising.
    """
    work = _stringify_stock_codes(cleaned_df)
    started = time.perf_counter()

    windows = _windows_cached(work, int(n_windows), int(min_baskets))
    included_count = int(windows["included"].sum())

    per_window = _mine_windows_cached(
        work, windows,
        float(min_support), float(min_confidence), float(min_lift),
        None if max_len is None else int(max_len),
        int(min_product_frequency),
    )
    matched = _match_cached(per_window, windows)
    if included_count == 0:
        labeled = matched.copy()
        labeled["lifecycle"] = pd.Series(dtype="object", index=labeled.index)
    else:
        labeled = _label_cached(matched, windows)

    info = {
        "n_windows": int(n_windows),
        "min_baskets": int(min_baskets),
        "min_support": float(min_support),
        "min_confidence": float(min_confidence),
        "min_lift": float(min_lift),
        "max_len": None if max_len is None else int(max_len),
        "min_product_frequency": int(min_product_frequency),
        "included_windows": included_count,
        "total_windows": int(len(windows)),
        "per_window_rules": int(len(per_window)),
        "runtime_s": round(time.perf_counter() - started, 3),
    }
    return windows, labeled, info


def load_precomputed_time_comparison(
    path: Any = DEFAULT_PRECOMPUTED_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Load the P7 precomputed UCI store for the Time Compare tab (S7 wiring).

    Returns ``(windows, labeled_rules, info)`` in exactly the shape
    :func:`run_time_comparison` produces, so the tab renders both paths
    identically; ``info["source"] == "precomputed"`` plus the store's
    provenance (source, generated_at, parameters) lets the tab label the
    snapshot honestly and run its staleness check against the store's own
    parameters. Loading never mines — the cached loader only reads JSON.
    """
    started = time.perf_counter()
    store = load_precomputed_rules_for_ui(path)
    params = dict(store.metadata.get("parameters") or {})
    windows = store.windows
    labeled = store.matched_rules
    info = {
        "n_windows": int(len(windows)),
        "min_baskets": int(windows["basket_count"].min()) if len(windows) else 0,
        "min_support": float(params.get("min_support", DEFAULT_WINDOW_MIN_SUPPORT)),
        "min_confidence": float(params.get("min_confidence", DEFAULT_MIN_CONFIDENCE)),
        "min_lift": float(params.get("min_lift", DEFAULT_MIN_LIFT)),
        "max_len": params.get("max_len", DEFAULT_MAX_LEN),
        "min_product_frequency": int(params.get("min_product_frequency", 5)),
        "included_windows": int(windows["included"].sum()) if len(windows) else 0,
        "total_windows": int(len(windows)),
        "per_window_rules": int(len(store.per_window_rules)),
        "runtime_s": round(time.perf_counter() - started, 3),
        "source": "precomputed",
        "store_source": store.metadata.get("source"),
        "generated_at": store.metadata.get("generated_at"),
        "algorithm": store.metadata.get("algorithm") or params.get("algorithm"),
    }
    return windows, labeled, info


def lifecycle_counts(labeled: pd.DataFrame) -> dict[str, int]:
    """Rule counts per lifecycle label, zero-filled in display order."""
    if labeled.empty or "lifecycle" not in labeled.columns:
        return {label: 0 for label in LIFECYCLE_ORDER}
    counts = labeled["lifecycle"].value_counts()
    return {label: int(counts.get(label, 0)) for label in LIFECYCLE_ORDER}


def lifecycle_chart(counts: dict[str, int]):
    """Bar chart of labeled-rule counts per lifecycle."""
    fig = px.bar(
        x=list(LIFECYCLE_ORDER),
        y=[counts.get(label, 0) for label in LIFECYCLE_ORDER],
        labels={"x": "Lifecycle", "y": "Rules"},
    )
    fig.update_layout(xaxis_title="Lifecycle", yaxis_title="Rules")
    return fig


def format_labeled_rules_for_display(
    labeled: pd.DataFrame,
    labels: Optional[dict[str, str]] = None,
    lifecycle: str = "All",
) -> pd.DataFrame:
    """
    Display-ready labeled-rules table, optionally filtered by lifecycle.

    ``lifecycle="All"`` keeps every rule; otherwise only rules with that
    exact label are shown. Returns an empty frame with
    ``DISPLAY_LABELED_COLUMNS`` for empty input.
    """
    labels = labels or {}
    if labeled.empty or "lifecycle" not in labeled.columns:
        return pd.DataFrame(columns=list(DISPLAY_LABELED_COLUMNS))

    subset = labeled if lifecycle == "All" else labeled[labeled["lifecycle"] == lifecycle]
    if subset.empty:
        return pd.DataFrame(columns=list(DISPLAY_LABELED_COLUMNS))

    return pd.DataFrame(
        {
            "Rule ID": subset["rule_id"].astype(str),
            "Antecedent": [_format_itemset(a, labels) for a in subset["antecedent"]],
            "Consequent": [_format_itemset(c, labels) for c in subset["consequent"]],
            "Lifecycle": subset["lifecycle"].astype(str),
            "Appearances": subset["appearances"].astype(int),
            "Windows present": [
                ", ".join(str(w) for w in present) for present in subset["windows_present"]
            ],
            "Mean support": subset["mean_support"].astype(float).round(4),
            "Mean confidence": subset["mean_confidence"].astype(float).round(4),
            "Mean lift": subset["mean_lift"].astype(float).round(4),
            "Max lift": subset["max_lift"].astype(float).round(4),
        }
    )


# ---------------------------------------------------------------------------
# Recommend-tab helpers (S5) — pure logic, no Streamlit rendering
# ---------------------------------------------------------------------------

#: Columns of the display-ready suggestions table.
DISPLAY_SUGGESTION_COLUMNS: tuple[str, ...] = (
    "Rank", "Suggested product", "Explanation", "Support", "Confidence", "Lift", "Rule ID",
)


def popularity_map(df: pd.DataFrame) -> dict[str, float]:
    """
    StockCode → number of distinct baskets containing it (fallback scores).

    StockCodes are normalised to strings (Excel-sourced numerics included).
    Returns ``{}`` for empty input or missing required columns.
    """
    if df.empty or not {"InvoiceNo", "StockCode"} <= set(df.columns):
        return {}
    work = _stringify_stock_codes(df)
    counts = work.groupby("StockCode")["InvoiceNo"].nunique()
    return {str(code): float(count) for code, count in counts.items()}


@st.cache_data(show_spinner=False)
def _popularity_cached(df: pd.DataFrame) -> dict[str, float]:
    """Basket-count popularity (cached — the Recommend tab needs it every rerun)."""
    return popularity_map(df)


def build_recommendations(
    cleaned_df: pd.DataFrame,
    rules_df: Optional[pd.DataFrame],
    cart_items: Iterable[Any],
    k: int,
) -> dict[str, Any]:
    """
    Build contract recommendations for a cart (see ``recommender_contract.md``).

    Converts mined rules to records, builds the popularity fallback scores
    from the same cleaned data (the full-data equivalent of Khushi's
    training-period popularity for the demo), and delegates all matching,
    ranking, explanation and fallback behaviour to ``recommend``.
    ``rules_df=None`` means no rules mined yet — fallback only.
    """
    records = rules_to_records(rules_df) if rules_df is not None else []
    cart = [str(item) for item in cart_items]
    return recommend(cart, records, k=int(k), popularity=_popularity_cached(cleaned_df))


def format_suggestions_for_display(
    result: dict[str, Any], labels: Optional[dict[str, str]] = None
) -> pd.DataFrame:
    """
    Display-ready suggestions table from a ``recommend`` result.

    Products use ``Description (StockCode)`` labels when available;
    explanations are shown verbatim from the contract (StockCodes with
    real rule metrics). Fallback suggestions (``rule_id == ""``) show
    ``"—"`` for metrics instead of their neutral 0.0 placeholders so
    they are never mistaken for measured rule metrics.
    """
    labels = labels or {}
    suggestions = result.get("suggestions", []) if result else []
    if not suggestions:
        return pd.DataFrame(columns=list(DISPLAY_SUGGESTION_COLUMNS))

    rows = []
    for suggestion in suggestions:
        code = str(suggestion["product"])
        is_fallback = not suggestion.get("rule_id")
        rows.append(
            {
                "Rank": int(suggestion["rank"]),
                "Suggested product": _display_label(code, labels.get(code)),
                "Explanation": str(suggestion["explanation"]),
                "Support": "—" if is_fallback else round(float(suggestion["support"]), 4),
                "Confidence": "—" if is_fallback else round(float(suggestion["confidence"]), 4),
                "Lift": "—" if is_fallback else round(float(suggestion["lift"]), 4),
                "Rule ID": str(suggestion.get("rule_id") or "—"),
            }
        )
    return pd.DataFrame(rows, columns=list(DISPLAY_SUGGESTION_COLUMNS))


# ---------------------------------------------------------------------------
# Evaluation-tab helpers (S6) — pure logic, no Streamlit rendering
# ---------------------------------------------------------------------------

#: Columns of the display-ready per-case evaluation details table.
DISPLAY_EVAL_DETAILS_COLUMNS: tuple[str, ...] = (
    "Invoice", "Hidden item", "Cart", "Recommended", "Baseline recommended",
    "Rule hit", "Baseline hit",
)


def evaluation_counts(result: Any) -> dict[str, int]:
    """Counts behind a HitRateResult: eligible baskets, cases, rule/baseline hits."""
    details = list(getattr(result, "details", []) or [])
    return {
        "eligible_baskets": int(getattr(result, "n_eligible_baskets", 0)),
        "cases": len(details),
        "hits": int(getattr(result, "n_hits", 0)),
        "baseline_hits": int(sum(1 for d in details if d.get("baseline_hit"))),
    }


def run_evaluation(
    cleaned_df: pd.DataFrame,
    *,
    train_fraction: float,
    k: int,
    min_support: float,
    min_confidence: float,
    min_lift: float,
    max_len: Optional[int],
    min_product_frequency: int = 5,
    algorithm: str = "apriori",
):
    """
    Time-split holdout evaluation for the Evaluation tab (K5–K7 via UI).

    Splits chronologically, mines rules on training data only, then runs
    leave-one-out hit-rate @ K for the recommender and the most-popular
    baseline. StockCodes are normalised first (Excel numerics would
    otherwise fail train mining). Returns ``(result, info)`` with the
    parameters, period labels, row/rule counts and runtime seconds.

    Raises ``ValueError`` (e.g. unparseable dates) for the caller to surface.
    """
    work = _stringify_stock_codes(cleaned_df)
    started = time.perf_counter()
    holdout = _build_holdout_cached(
        work,
        float(train_fraction),
        float(min_support),
        float(min_confidence),
        float(min_lift),
        None if max_len is None else int(max_len),
        int(min_product_frequency),
        str(algorithm),
    )
    result = _evaluate_cached(holdout, int(k))
    counts = evaluation_counts(result)
    info = {
        "train_fraction": float(train_fraction),
        "k": int(k),
        "min_support": float(min_support),
        "min_confidence": float(min_confidence),
        "min_lift": float(min_lift),
        "max_len": None if max_len is None else int(max_len),
        "min_product_frequency": int(min_product_frequency),
        "algorithm": str(algorithm),
        "cutoff": str(holdout.split.cutoff),
        "train_period": holdout.split.train_period,
        "test_period": holdout.split.test_period,
        "train_rows": int(len(holdout.split.train)),
        "test_rows": int(len(holdout.split.test)),
        "train_rules": int(len(holdout.rules)),
        "cases": counts["cases"],
        "baseline_hits": counts["baseline_hits"],
        "runtime_s": round(time.perf_counter() - started, 3),
    }
    return result, info


def hit_rate_chart(result: Any):
    """Bar chart: rule-based hit rate @ K vs popularity baseline."""
    baseline = getattr(result, "baseline_hit_rate_at_k", None)
    fig = px.bar(
        x=["Rule-based recommendations", "Most-popular baseline"],
        y=[float(result.hit_rate_at_k), float(baseline or 0.0)],
        labels={"x": "Method", "y": f"Hit rate @ {result.k}"},
    )
    fig.update_layout(yaxis_title=f"Hit rate @ {result.k}", xaxis_title=None, yaxis_range=[0, 1])
    return fig


def format_evaluation_details_for_display(
    result: Any,
    labels: Optional[dict[str, str]] = None,
    limit: int = 100,
) -> pd.DataFrame:
    """First ``limit`` leave-one-out cases as a display table (labels applied)."""
    labels = labels or {}
    details = list(getattr(result, "details", []) or [])[: int(limit)]
    if not details:
        return pd.DataFrame(columns=list(DISPLAY_EVAL_DETAILS_COLUMNS))

    def _join(codes: Iterable[Any]) -> str:
        parts = [_display_label(str(code), labels.get(str(code))) for code in codes]
        return ", ".join(parts) if parts else "—"

    return pd.DataFrame(
        {
            "Invoice": [str(d["invoice"]) for d in details],
            "Hidden item": [
                _display_label(str(d["hidden_item"]), labels.get(str(d["hidden_item"])))
                for d in details
            ],
            "Cart": [_join(d["cart"]) for d in details],
            "Recommended": [_join(d["recommended"]) for d in details],
            "Baseline recommended": [_join(d["baseline_recommended"]) for d in details],
            "Rule hit": ["Yes" if d["hit"] else "No" for d in details],
            "Baseline hit": ["Yes" if d["baseline_hit"] else "No" for d in details],
        },
        columns=list(DISPLAY_EVAL_DETAILS_COLUMNS),
    )


# ---------------------------------------------------------------------------
# Shared session data (S7) — one cleaned dataset feeds every tab
# ---------------------------------------------------------------------------

def get_cleaned_df() -> Optional[pd.DataFrame]:
    """
    The shared cleaned dataset for all tabs, or ``None`` before mapping.

    ``main()`` normally populates it (via :func:`sync_cleaned_state`) right
    after the column mapping is applied; the fallback here cleans the mapped
    frame on first use so a tab rendered without that sync still works.
    """
    cleaned_df = st.session_state.get("cleaned_df")
    if cleaned_df is not None:
        return cleaned_df
    mapped_df = st.session_state.get("mapped_df")
    if mapped_df is None:
        return None
    try:
        cleaned_df, report = _clean_cached(mapped_df)
    except Exception as exc:  # S8: bad types must not crash every tab
        st.session_state["cleaning_error"] = f"{exc}"
        return None
    sync_cleaned_state(st.session_state, mapped_df, cleaned_df, report)
    return cleaned_df


def run_static_mining(
    cleaned_df: pd.DataFrame,
    thresholds: dict[str, Any],
    min_product_frequency: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Mine static rules and store them for the Rules/Recommend tabs (S7).

    Single entry point behind both the sidebar **Mine** button and the
    Rules tab's **Mine rules** button, so both paths share one cached
    pipeline and one session slot (``rules_df``/``rules_info``).
    """
    rules, info = mine_rules_for_ui(
        cleaned_df,
        min_support=thresholds["min_support"],
        min_confidence=thresholds["min_confidence"],
        min_lift=thresholds["min_lift"],
        max_len=thresholds["max_len"],
        min_product_frequency=int(min_product_frequency),
    )
    st.session_state["rules_df"] = rules
    st.session_state["rules_info"] = info
    return rules, info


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


def render_sidebar_mine() -> None:
    """
    Sidebar status + **Mine** button (S7 lazy-load trigger, UI contract).

    Nothing mines on load or on mapping — clicking Mine (or **Mine rules**
    in the Rules tab) runs the cached static pipeline once and shares the
    result with the Rules and Recommend tabs. The caption shows whether
    data/rules are ready so the lazy state is visible, not a silent no-op.
    """
    st.sidebar.header("Mine")
    st.sidebar.caption(
        "Runs static Apriori once (cached) with the thresholds above; "
        "the Rules and Recommend tabs share the result."
    )

    if st.sidebar.button(
        "Mine",
        key="sidebar_mine_button",
        help="Run Apriori once with the sidebar thresholds (cached) and share "
             "the rules with the Rules and Recommend tabs.",
    ):
        cleaned_df = get_cleaned_df()
        if cleaned_df is None or cleaned_df.empty:
            st.sidebar.warning(
                "No cleaned data to mine yet — upload a file and apply the "
                "column mapping above first."
            )
            return
        thresholds = st.session_state.get(
            "thresholds",
            {
                "min_support": float(DEFAULT_MIN_SUPPORT),
                "min_confidence": float(DEFAULT_MIN_CONFIDENCE),
                "min_lift": float(DEFAULT_MIN_LIFT),
                "max_len": int(DEFAULT_MAX_LEN),
            },
        )
        min_product_frequency = int(
            st.session_state.get("rules_min_product_frequency", 5)
        )
        try:
            rules, info = run_static_mining(
                cleaned_df, thresholds, min_product_frequency
            )
        except Exception as exc:  # S8: surface, never a bare traceback
            st.session_state.pop("rules_df", None)
            st.session_state.pop("rules_info", None)
            st.sidebar.error(f"Mining failed: {exc}")
            return
        st.sidebar.success(
            f"Mined {len(rules):,} rules from {info['baskets']:,} baskets "
            f"in {info['runtime_s']:.2f} s."
        )

    # Status captions AFTER the button handler (S8): they reflect this
    # run's sync/mining instead of lagging one rerun behind.
    cleaned_df = st.session_state.get("cleaned_df")
    rules_df = st.session_state.get("rules_df")
    if cleaned_df is None:
        st.sidebar.caption("Data: not loaded yet — upload a file and apply the column mapping.")
    else:
        st.sidebar.caption(f"Data: ready ({len(cleaned_df):,} cleaned rows).")
    if rules_df is None:
        st.sidebar.caption("Static rules: not mined yet.")
    else:
        st.sidebar.caption(f"Static rules: {len(rules_df):,} mined — see Rules/Recommend tabs.")


def render_sidebar_about() -> None:
    """Sidebar guidance panel (S8 polish): how to drive the demo + honesty rule."""
    with st.sidebar.expander("About & how to use"):
        st.markdown(
            "**Retail Basket Intelligence** (BCS586) — time-aware, explainable "
            "market basket analysis. Team: Likhith (data), Pragathi (mining), "
            "Khushi (recommender/evaluation), S B Adhya (interface/docs)."
        )
        st.markdown(
            "**1.** Upload a retail CSV/Excel (or tick the bundled UCI "
            "dataset) and apply the column mapping.  "
            "**2.** Set mining thresholds, then click **Mine** in the sidebar "
            "or **Mine rules** in the Rules tab.  "
            "**3.** Explore charts appear automatically; Time Compare, "
            "Recommend and Evaluation each run from their own button."
        )
        st.markdown(
            "**Honesty rule:** the dashboard only shows numbers computed live "
            "from your mapped data — or, for the ticked precomputed option in "
            "Time Compare, a clearly-labelled bundled-UCI snapshot. Nothing "
            "here presents illustrative results as measured ones."
        )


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
                "The tabs below build on this mapped data."
            )

    mapped_df = st.session_state.get("mapped_df")
    if mapped_df is not None and st.session_state.get("data_source_name") == source_name:
        st.caption(
            f"Currently mapped: {len(mapped_df):,} rows, "
            f"columns {', '.join(mapped_df.columns)}."
        )


# ---------------------------------------------------------------------------
# Explore/Rules/Time Compare/Recommend/Evaluation tabs (S2–S6)
# ---------------------------------------------------------------------------


def render_explore_tab() -> None:
    """S2: KPIs and Plotly charts from cleaned mapped data."""
    st.header("Explore")

    cleaned_df = get_cleaned_df()
    if cleaned_df is None:
        st.info(
            "Upload a file and apply the column mapping above — top products, "
            "basket size distribution and sales over time will appear here "
            "from the cleaned data."
        )
        return

    report = st.session_state.get("cleaning_report")
    if report:
        st.caption(
            f"Cleaning: {report['before_rows']:,} → {report['after_rows']:,} rows "
            f"(removed {report['removed_missing_keys']:,} missing keys, "
            f"{report['removed_cancelled_invoices']:,} cancelled, "
            f"{report['removed_nonpositive_qty_price']:,} non-positive qty/price, "
            f"{report['removed_duplicates']:,} duplicates)."
        )
    if cleaned_df.empty:
        st.warning("No valid rows remain after cleaning — check the column mapping above.")
        return

    start, end = date_bounds(cleaned_df)
    kpi_rows, kpi_invoices, kpi_products, kpi_dates = st.columns(4)
    kpi_rows.metric("Cleaned rows", f"{len(cleaned_df):,}")
    kpi_invoices.metric("Invoices", f"{cleaned_df['InvoiceNo'].nunique():,}")
    kpi_products.metric("Products", f"{cleaned_df['StockCode'].nunique():,}")
    kpi_dates.metric("Date range", f"{start} → {end}" if start != "—" else "—")

    top = _top_products_cached(cleaned_df)
    st.subheader("Top products by quantity sold")
    if top.empty:
        st.info("No products to rank in the cleaned data.")
    else:
        st.plotly_chart(top_products_chart(top))
        with st.expander(f"Top {len(top)} products (table)"):
            st.dataframe(
                top.drop(columns=["label"]).rename(
                    columns={
                        "StockCode": "StockCode",
                        "Description": "Description",
                        "quantity_sold": "Quantity sold",
                        "revenue": "Revenue",
                        "baskets": "Baskets",
                        "lines": "Lines",
                    }
                )
            )

    sizes = _basket_sizes_cached(cleaned_df)
    st.subheader("Basket size distribution")
    if sizes.empty:
        st.info("No baskets to measure in the cleaned data.")
    else:
        st.caption(
            f"Distinct products per invoice — mean {sizes.mean():.1f}, "
            f"median {sizes.median():.0f}, max {sizes.max():,.0f} "
            f"across {len(sizes):,} invoices."
        )
        st.plotly_chart(basket_size_chart(sizes))

    sales = _sales_over_time_cached(cleaned_df)
    st.subheader("Sales over time (daily revenue)")
    if sales.empty:
        st.info("No parseable InvoiceDate values — sales over time cannot be drawn.")
    else:
        st.plotly_chart(sales_over_time_chart(sales))


def render_rules_tab() -> None:
    """S3: mine static Apriori rules on demand and display the rule table."""
    st.header("Rules")

    cleaned_df = get_cleaned_df()
    if cleaned_df is None:
        st.info(
            "Upload a file and apply the column mapping above — mined "
            "association rules with support, confidence and lift will "
            "appear here. Set thresholds in the sidebar first."
        )
        return

    if cleaned_df.empty:
        st.warning("No valid rows after cleaning — check the column mapping above.")
        return

    thresholds = st.session_state.get(
        "thresholds",
        {
            "min_support": float(DEFAULT_MIN_SUPPORT),
            "min_confidence": float(DEFAULT_MIN_CONFIDENCE),
            "min_lift": float(DEFAULT_MIN_LIFT),
            "max_len": int(DEFAULT_MAX_LEN),
        },
    )

    control_col, button_col = st.columns([2, 1])
    with control_col:
        min_product_frequency = st.number_input(
            "Min product frequency (baskets)",
            min_value=1, step=1, value=5,
            key="rules_min_product_frequency",
            help="Products appearing in fewer baskets than this are excluded "
                 "from the basket matrix (memory guard for large files; "
                 "lower it for small demo files).",
        )
    with button_col:
        st.write("")  # align with the number input
        mine_clicked = st.button("Mine rules", key="mine_rules_button")

    if mine_clicked:
        try:
            run_static_mining(cleaned_df, thresholds, int(min_product_frequency))
        except Exception as exc:  # S8: surface mining errors in the tab
            st.session_state.pop("rules_df", None)
            st.session_state.pop("rules_info", None)
            st.error(f"Mining failed: {exc}")

    rules = st.session_state.get("rules_df")
    info = st.session_state.get("rules_info")
    if rules is None or info is None:
        st.info(
            "No rules mined yet — click **Mine rules** here (or **Mine** in "
            "the sidebar) to run Apriori on the cleaned baskets using the "
            "sidebar thresholds."
        )
        return

    current_params = {
        "min_support": float(thresholds["min_support"]),
        "min_confidence": float(thresholds["min_confidence"]),
        "min_lift": float(thresholds["min_lift"]),
        "max_len": thresholds["max_len"],
        "min_product_frequency": int(min_product_frequency),
    }
    if params_changed(info, current_params):
        st.warning(
            "Thresholds changed since the last mining run — click "
            "**Mine rules** (or the sidebar **Mine** button) again to refresh."
        )

    st.caption(
        f"Mined {len(rules):,} rules from {info['baskets']:,} baskets × "
        f"{info['products_after']:,} products "
        f"({info['products_before']:,} before frequency filter ≥ "
        f"{info['min_product_frequency']}) at support ≥ {info['min_support']:.3f}, "
        f"confidence ≥ {info['min_confidence']:.2f}, lift ≥ {info['min_lift']:.1f}, "
        f"max_len = {info['max_len']} in {info['runtime_s']:.2f} s."
    )

    if rules.empty:
        st.warning(
            "No rules passed the current thresholds — try lowering Min Support "
            "or Min Confidence in the sidebar, or the product frequency above."
        )
        return

    metric_count, metric_lift, metric_conf = st.columns(3)
    metric_count.metric("Rules found", f"{len(rules):,}")
    metric_lift.metric("Max lift", f"{rules['lift'].max():.2f}")
    metric_conf.metric("Max confidence", f"{rules['confidence'].max():.2f}")

    display = format_rules_for_display(rules, _label_map_cached(cleaned_df))
    st.dataframe(display)
    st.download_button(
        "Download rules (CSV)",
        data=display.to_csv(index=False).encode("utf-8"),
        file_name="rules.csv",
        mime="text/csv",
        key="download_rules_button",
    )


def render_time_compare_tab() -> None:
    """S4: per-window mining + lifecycle labels (stable/emerging/fading/seasonal)."""
    st.header("Time Compare")

    # S7 wiring of Pragathi's P7 store: when ticked, the run below loads the
    # bundled UCI snapshot (cached JSON read) instead of mining the uploaded
    # file live. Unlike live mining it needs no uploaded data, so the
    # checkbox renders before the cleaned-data guard.
    use_precomputed = False
    if precomputed_rules_available():
        use_precomputed = st.checkbox(
            "Use precomputed UCI store (bundled snapshot — no live mining)",
            key="tc_use_precomputed",
            help="Loads data/precomputed_rules.json (P7): windows, per-window "
                 "rules and labelled rules mined once from the bundled UCI "
                 "dataset. It is a snapshot of that dataset at its stored "
                 "parameters — not mined from any file you upload here.",
        )

    cleaned_df = get_cleaned_df()
    if cleaned_df is None and not use_precomputed:
        st.info(
            "Upload a file and apply the column mapping above — rules will "
            "be mined per time window and labelled stable, emerging, "
            "fading or seasonal here. Or tick the precomputed-store box "
            "above to view the bundled UCI snapshot without uploading."
        )
        return

    if cleaned_df is not None and cleaned_df.empty and not use_precomputed:
        st.warning("No valid rows after cleaning — check the column mapping above.")
        return

    thresholds = st.session_state.get(
        "thresholds",
        {
            "min_support": float(DEFAULT_MIN_SUPPORT),
            "min_confidence": float(DEFAULT_MIN_CONFIDENCE),
            "min_lift": float(DEFAULT_MIN_LIFT),
            "max_len": int(DEFAULT_MAX_LEN),
        },
    )

    col_windows, col_baskets, col_support, col_freq = st.columns(4)
    with col_windows:
        n_windows = st.number_input(
            "Windows", min_value=2, max_value=36, step=1,
            value=int(DEFAULT_N_WINDOWS), key="tc_n_windows",
            help="Equal-length time windows across the data's date range.",
        )
    with col_baskets:
        min_baskets = st.number_input(
            "Min baskets per window", min_value=1, step=1,
            value=int(DEFAULT_MIN_BASKETS), key="tc_min_baskets",
            help="Windows with fewer unique invoices are flagged undersized "
                 "and excluded from mining/labelling.",
        )
    with col_support:
        window_min_support = st.slider(
            "Window min support", min_value=0.005, max_value=0.5, step=0.005,
            value=float(DEFAULT_WINDOW_MIN_SUPPORT), format="%.3f",
            key="tc_min_support",
            help="Support within each window. Defaults to the window-mining "
                 "default (0.025), not the sidebar static support: windows "
                 "have far fewer baskets, so 0.02 yields ~160k rule rows "
                 "on UCI instead of ~2k.",
        )
    with col_freq:
        min_product_frequency = st.number_input(
            "Min product frequency (baskets/window)", min_value=1, step=1, value=5,
            key="tc_min_product_frequency",
            help="Per-window rare-product filter for the basket matrices.",
        )

    if st.button("Run time comparison", key="tc_run_button"):
        try:
            if use_precomputed:
                windows, labeled, info = load_precomputed_time_comparison()
            else:
                windows, labeled, info = run_time_comparison(
                    cleaned_df,
                    n_windows=int(n_windows),
                    min_baskets=int(min_baskets),
                    min_support=float(window_min_support),
                    min_confidence=thresholds["min_confidence"],
                    min_lift=thresholds["min_lift"],
                    max_len=thresholds["max_len"],
                    min_product_frequency=int(min_product_frequency),
                )
        except (ValueError, FileNotFoundError, OSError) as exc:
            st.session_state.pop("tc_windows", None)
            st.session_state.pop("tc_labeled_rules", None)
            st.session_state.pop("tc_info", None)
            st.error(f"Time comparison could not run: {exc}")
            return
        st.session_state["tc_windows"] = windows
        st.session_state["tc_labeled_rules"] = labeled
        st.session_state["tc_info"] = info

    windows = st.session_state.get("tc_windows")
    labeled = st.session_state.get("tc_labeled_rules")
    info = st.session_state.get("tc_info")
    if windows is None or labeled is None or info is None:
        st.info(
            "No time comparison yet — set the window controls above and click "
            "**Run time comparison** (confidence/lift/max_len come from the "
            "sidebar thresholds), or tick the precomputed-store box to load "
            "the bundled UCI snapshot instead of mining live."
        )
        return

    current_params = {
        "n_windows": int(n_windows),
        "min_baskets": int(min_baskets),
        "min_support": float(window_min_support),
        "min_confidence": float(thresholds["min_confidence"]),
        "min_lift": float(thresholds["min_lift"]),
        "max_len": thresholds["max_len"],
        "min_product_frequency": int(min_product_frequency),
    }
    if info.get("source") == "precomputed":
        # The store ignores the window controls; only its mining parameters
        # can diverge from the current sidebar/tab settings.
        mining_params = {
            key: current_params[key]
            for key in (
                "min_support", "min_confidence", "min_lift",
                "max_len", "min_product_frequency",
            )
        }
        if params_changed(info, mining_params):
            st.warning(
                "Current thresholds differ from the parameters this snapshot "
                "was mined with — untick the precomputed-store box and run "
                "again for live mining at the current settings."
            )
        st.info(
            f"Precomputed snapshot (P7) · source: {info.get('store_source')} · "
            f"generated {info.get('generated_at')} · algorithm "
            f"{info.get('algorithm')}. Loaded from the cached JSON store — "
            "not mined from any file uploaded in this session."
        )
    elif params_changed(info, current_params):
        st.warning(
            "Window controls/thresholds changed since the last run — click "
            "**Run time comparison** again to refresh."
        )

    st.caption(
        f"{info['included_windows']} of {info['total_windows']} windows included; "
        f"{info['per_window_rules']:,} rule-window rows "
        f"{'loaded from store' if info.get('source') == 'precomputed' else 'mined'} at window support ≥ "
        f"{info['min_support']:.3f}, confidence ≥ {info['min_confidence']:.2f}, "
        f"lift ≥ {info['min_lift']:.1f}, max_len = {info['max_len']}, product "
        f"frequency ≥ {info['min_product_frequency']} in {info['runtime_s']:.2f} s."
    )

    st.subheader("Time windows")
    excluded = int((~windows["included"].astype(bool)).sum())
    if excluded:
        st.warning(
            f"{excluded} window(s) are undersized (below {info['min_baskets']} "
            "baskets) and were excluded from mining and labelling."
        )
    st.dataframe(
        windows.rename(
            columns={
                "window": "Window",
                "start": "Start",
                "end": "End (exclusive)",
                "basket_count": "Baskets",
                "included": "Included",
                "reason": "Reason",
            }
        )
    )

    counts = lifecycle_counts(labeled)
    st.subheader("Rule lifecycles")
    metric_cols = st.columns(4)
    for column, label in zip(metric_cols, LIFECYCLE_ORDER):
        column.metric(label.capitalize(), f"{counts[label]:,}")
    if labeled.empty:
        st.warning(
            "No rules were mined in any included window — try lowering the "
            "window min support or the product frequency."
        )
        return
    st.plotly_chart(lifecycle_chart(counts))

    lifecycle_filter = st.selectbox(
        "Lifecycle filter",
        ["All", *LIFECYCLE_ORDER],
        key="tc_lifecycle_filter",
    )
    tab_labels = _label_map_cached(cleaned_df) if cleaned_df is not None else {}
    display = format_labeled_rules_for_display(labeled, tab_labels, lifecycle_filter)
    st.caption(f"Showing {len(display):,} of {len(labeled):,} labeled rules.")
    st.dataframe(display)
    st.download_button(
        "Download labeled rules (CSV)",
        data=display.to_csv(index=False).encode("utf-8"),
        file_name="time_compare_rules.csv",
        mime="text/csv",
        key="tc_download_button",
        disabled=display.empty,
    )


def render_recommend_tab() -> None:
    """S5: cart multiselect → ranked, explained suggestions (REC-01)."""
    st.header("Recommend")

    cleaned_df = get_cleaned_df()
    if cleaned_df is None:
        st.info(
            "Upload a file and apply the column mapping above — pick a "
            "cart here to get ranked, explained product suggestions."
        )
        return

    if cleaned_df.empty:
        st.warning("No valid rows after cleaning — check the column mapping above.")
        return

    labels = _label_map_cached(cleaned_df)
    popularity = _popularity_cached(cleaned_df)
    options = sorted(popularity, key=lambda code: (-popularity[code], code))
    # S8: drop cart picks from a previous dataset before the widget renders,
    # so switching files never leaves invalid multiselect values behind.
    prune_session_cart(st.session_state, options)

    rules_df = st.session_state.get("rules_df")
    if rules_df is None:
        st.info(
            "No rules mined yet — recommendations will use the popularity "
            "fallback only. Click **Mine** in the sidebar (or mine in the "
            "**Rules** tab) first for rule-based suggestions with explanations."
        )

    cart = st.multiselect(
        "Cart — select products",
        options=options,
        format_func=lambda code: _display_label(code, labels.get(code)),
        key="rec_cart",
        help="Suggestions only include products not already in the cart.",
    )
    top_k = st.slider(
        "Suggestions (top-K)", min_value=1, max_value=20, step=1,
        value=int(RECOMMENDER_DEFAULT_K), key="rec_k",
    )

    if st.button("Recommend", key="rec_run_button"):
        if not cart:
            st.session_state.pop("rec_result", None)
            st.session_state.pop("rec_params", None)
            st.warning("Select at least one product to get recommendations.")
        else:
            try:
                result = build_recommendations(cleaned_df, rules_df, cart, int(top_k))
            except Exception as exc:  # S8: surface, never a bare traceback
                st.session_state.pop("rec_result", None)
                st.session_state.pop("rec_params", None)
                st.error(f"Recommendations could not be built: {exc}")
            else:
                st.session_state["rec_result"] = result
                st.session_state["rec_params"] = {
                    "cart": [str(code) for code in cart],
                    "k": int(top_k),
                    "rules_count": 0 if rules_df is None else int(len(rules_df)),
                }

    result = st.session_state.get("rec_result")
    params = st.session_state.get("rec_params")
    if result is None or params is None:
        return

    current_rules_count = 0 if rules_df is None else int(len(rules_df))
    if params_changed(
        params,
        {
            "cart": [str(code) for code in cart],
            "k": int(top_k),
            "rules_count": current_rules_count,
        },
    ):
        st.warning(
            "Cart, top-K or mined rules changed since the last recommendation "
            "— click **Recommend** again to refresh."
        )

    suggestions = result.get("suggestions", [])
    metric_count, metric_source = st.columns(2)
    metric_count.metric("Suggestions", f"{len(suggestions):,}")
    metric_source.metric(
        "Source", "Popularity fallback" if result.get("fallback_used") else "Mined rules"
    )

    if result.get("fallback_used"):
        st.info(
            "No mined rule matched this cart — showing the most popular "
            "items instead (cold-start fallback)."
        )
    if not suggestions:
        st.warning(
            "No suggestions available — the cart already covers the popular "
            "products. Remove an item or mine rules with lower thresholds."
        )
        return

    for suggestion in suggestions:
        code = str(suggestion["product"])
        st.markdown(
            f"{int(suggestion['rank'])}. **{_display_label(code, labels.get(code))}**"
            f" — {suggestion['explanation']}"
        )

    with st.expander("Suggestions (table)"):
        suggestions_display = format_suggestions_for_display(result, labels)
        st.dataframe(suggestions_display)
        st.caption(
            "Explanations are generated verbatim by the recommender contract "
            "(StockCodes with real rule metrics; fallback metrics show —)."
        )
        st.download_button(
            "Download suggestions (CSV)",
            data=suggestions_display.to_csv(index=False).encode("utf-8"),
            file_name="recommendations.csv",
            mime="text/csv",
            key="rec_download_button",
        )


def render_evaluation_tab() -> None:
    """S6: time-split hit-rate @ K vs most-popular baseline (EVAL-01)."""
    st.header("Evaluation")

    cleaned_df = get_cleaned_df()
    if cleaned_df is None:
        st.info(
            "Upload a file and apply the column mapping above — hit rate "
            "at K vs the most-popular baseline will appear here."
        )
        return

    if cleaned_df.empty:
        st.warning("No valid rows after cleaning — check the column mapping above.")
        return

    thresholds = st.session_state.get(
        "thresholds",
        {
            "min_support": float(DEFAULT_MIN_SUPPORT),
            "min_confidence": float(DEFAULT_MIN_CONFIDENCE),
            "min_lift": float(DEFAULT_MIN_LIFT),
            "max_len": int(DEFAULT_MAX_LEN),
        },
    )

    col_algo, col_frac, col_k, col_freq = st.columns(4)
    with col_algo:
        algorithm = st.selectbox(
            "Train miner", ["apriori", "fpgrowth"], key="eval_algorithm",
            help="Miner for training-period rules (P6 comparison).",
        )
    with col_frac:
        train_fraction = st.slider(
            "Train fraction of date range", min_value=0.5, max_value=0.9, step=0.05,
            value=0.7, format="%.2f", key="eval_train_fraction",
            help="Earlier fraction trains; the later remainder is the "
                 "chronological test period (no leakage).",
        )
    with col_k:
        top_k = st.slider(
            "Top-K", min_value=1, max_value=20, step=1,
            value=int(RECOMMENDER_DEFAULT_K), key="eval_k",
        )
    with col_freq:
        min_product_frequency = st.number_input(
            "Min product frequency (train baskets)", min_value=1, step=1, value=5,
            key="eval_min_product_frequency",
            help="Rare-product filter for the training basket matrix.",
        )

    if st.button("Run evaluation", key="eval_run_button"):
        try:
            result, info = run_evaluation(
                cleaned_df,
                train_fraction=float(train_fraction),
                k=int(top_k),
                min_support=thresholds["min_support"],
                min_confidence=thresholds["min_confidence"],
                min_lift=thresholds["min_lift"],
                max_len=thresholds["max_len"],
                min_product_frequency=int(min_product_frequency),
                algorithm=algorithm,
            )
        except ValueError as exc:
            st.session_state.pop("eval_result", None)
            st.session_state.pop("eval_info", None)
            st.error(f"Evaluation could not run: {exc}")
            return
        st.session_state["eval_result"] = result
        st.session_state["eval_info"] = info

    result = st.session_state.get("eval_result")
    info = st.session_state.get("eval_info")
    if result is None or info is None:
        st.info(
            "No evaluation yet — set the controls above and click "
            "**Run evaluation**. Each eligible test basket is evaluated "
            "leave-one-out, for both the recommender and the baseline. "
            "On the full UCI file this is ~224k cases and took ~10 minutes "
            "when measured — raise the train fraction or use a smaller "
            "file for a quicker run."
        )
        return

    current_params = {
        "train_fraction": float(train_fraction),
        "k": int(top_k),
        "min_support": float(thresholds["min_support"]),
        "min_confidence": float(thresholds["min_confidence"]),
        "min_lift": float(thresholds["min_lift"]),
        "max_len": thresholds["max_len"],
        "min_product_frequency": int(min_product_frequency),
        "algorithm": algorithm,
    }
    if params_changed(info, current_params):
        st.warning(
            "Controls/thresholds changed since the last evaluation — click "
            "**Run evaluation** again to refresh."
        )

    st.caption(
        f"Train {info['train_period']} ({info['train_rows']:,} rows) → "
        f"test {info['test_period']} ({info['test_rows']:,} rows), cutoff "
        f"{info['cutoff']}; {info['train_rules']:,} rules mined on train only "
        f"({info['algorithm']}, support ≥ {info['min_support']:.3f}, confidence ≥ "
        f"{info['min_confidence']:.2f}, lift ≥ {info['min_lift']:.1f}) in "
        f"{info['runtime_s']:.2f} s."
    )

    counts = evaluation_counts(result)
    metric_hit, metric_base, metric_baskets, metric_cases = st.columns(4)
    metric_hit.metric(f"Hit rate @ {result.k}", f"{result.hit_rate_at_k:.1%}")
    metric_base.metric(
        f"Baseline hit rate @ {result.k}",
        f"{(result.baseline_hit_rate_at_k or 0.0):.1%}",
    )
    metric_baskets.metric("Eligible test baskets", f"{counts['eligible_baskets']:,}")
    metric_cases.metric("Leave-one-out cases", f"{counts['cases']:,}")

    if counts["cases"] == 0:
        st.warning(
            "No eligible test baskets (each needs ≥2 distinct products) — "
            "lower the train fraction so more multi-item baskets land in test."
        )
        return

    st.plotly_chart(hit_rate_chart(result))
    delta = result.hit_rate_at_k - (result.baseline_hit_rate_at_k or 0.0)
    st.caption(
        f"Rule-based minus baseline hit rate: {delta:+.1%} at K={result.k} on "
        "this data split. Both rates are computed live here from the cleaned "
        "data — not illustrative numbers."
    )

    with st.expander("Per-case details (first 100)"):
        eval_display = format_evaluation_details_for_display(
            result, _label_map_cached(cleaned_df)
        )
        st.dataframe(eval_display)
        st.download_button(
            "Download evaluation details (first 100 cases, CSV)",
            data=eval_display.to_csv(index=False).encode("utf-8"),
            file_name="evaluation_details.csv",
            mime="text/csv",
            key="eval_download_button",
            disabled=eval_display.empty,
        )


def render_tabs() -> None:
    tabs = st.tabs(["Explore", "Rules", "Time Compare", "Recommend", "Evaluation"])
    with tabs[0]:
        render_explore_tab()
    with tabs[1]:
        render_rules_tab()
    with tabs[2]:
        render_time_compare_tab()
    with tabs[3]:
        render_recommend_tab()
    with tabs[4]:
        render_evaluation_tab()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="Retail Basket Intelligence", layout="wide")

    raw_df, source_name = render_sidebar_data_source()
    render_sidebar_thresholds()
    # NOTE (S8): the sidebar Mine/About sections render AFTER the mapping +
    # cleaning sync below, so their status captions and the Mine handler
    # always see this run's cleaned data instead of last run's state.

    st.title("Retail Basket Intelligence")
    st.subheader("Time-Aware Market Basket Analysis & Explainable Cart Recommendations")
    st.caption(
        "BCS586 mini project · AJ Institute of Engineering & Technology, Mangaluru · "
        "Demonstration dataset: UCI Online Retail"
    )

    mapped_df = st.session_state.get("mapped_df")
    if raw_df is None:
        # No data source: every derived result is invalid (S7 state sync —
        # one place owns the key list, see src/utils.py).
        clear_downstream_state(st.session_state)
        st.session_state.pop("mapped_df", None)
        st.session_state.pop("data_fingerprint", None)
        st.session_state.pop("_data_source_id", None)
        st.session_state.pop("_data_signature", None)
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

        if mapped_df is not None and (
            st.session_state.get("data_source_name") == (source_name or "")
        ):
            # S7: clean the mapped data ONCE here (cached) and share it with
            # all five tabs. Syncing fingerprints the mapped frame and, when
            # the data changed, clears rules/time/recommend/evaluation
            # results mined from the previous dataset.
            # S8: a cleaning failure (e.g. non-numeric Quantity) is shown
            # here and leaves no cleaned data — tabs prompt for a fix
            # instead of crashing. The mapping itself is kept for re-apply.
            try:
                cleaned_df, report = _clean_cached(mapped_df)
            except Exception as exc:
                clear_downstream_state(st.session_state)
                st.session_state["cleaning_error"] = f"{exc}"
                st.error(
                    f"Cleaning failed: {exc}. Check the column mapping and "
                    "that Quantity/UnitPrice are numeric, then re-apply the "
                    "mapping."
                )
            else:
                st.session_state.pop("cleaning_error", None)
                sync_cleaned_state(
                    st.session_state, mapped_df, cleaned_df, report
                )
        elif mapped_df is not None:
            # A new file is selected but its mapping has not been applied
            # yet — the stored mapping/results belong to the previous file,
            # so drop them rather than showing stale tab results.
            clear_downstream_state(st.session_state)
            st.session_state.pop("mapped_df", None)
            st.session_state.pop("data_fingerprint", None)
            st.session_state.pop("_data_source_id", None)
            st.session_state.pop("_data_signature", None)
            mapped_df = None

    render_sidebar_mine()
    render_sidebar_about()
    render_tabs()

    if raw_df is not None:
        # S8 pipeline status footer: rendered after the tabs so it reflects
        # results mined/evaluated during this same run, not the last one.
        st.divider()
        st.caption(
            "Pipeline status · " + build_pipeline_status(st.session_state, source_name)
        )


if __name__ == "__main__":
    main()
