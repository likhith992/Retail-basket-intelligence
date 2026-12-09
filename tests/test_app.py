"""
Unit tests for the S1 Streamlit scaffold helpers and app smoke test.

The pure helpers (mapping suggestion/validation, file reading) are tested
directly; the AppTest smoke test checks the S1 acceptance criteria:
app runs, uploader present, sidebar threshold sliders functional.
"""

import io
from pathlib import Path

import pandas as pd
import pytest

APP_PATH = str(Path(__file__).resolve().parent.parent / "src" / "app.py")

from src.app import (
    NOT_MAPPED,
    read_transaction_file,
    suggest_mapping,
    validate_mapping,
)

UCI_COLUMNS = [
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country",
]


# --- suggest_mapping -------------------------------------------------------

def test_suggest_mapping_exact_uci_headers():
    suggestion = suggest_mapping(UCI_COLUMNS)
    assert suggestion == {col: col for col in UCI_COLUMNS}


def test_suggest_mapping_case_and_aliases():
    columns = ["Invoice Number", "SKU", "Product Name", "Qty", "Date", "Price"]
    suggestion = suggest_mapping(columns)
    assert suggestion["InvoiceNo"] == "Invoice Number"
    assert suggestion["StockCode"] == "SKU"
    assert suggestion["Description"] == "Product Name"
    assert suggestion["Quantity"] == "Qty"
    assert suggestion["InvoiceDate"] == "Date"
    assert suggestion["UnitPrice"] == "Price"
    assert suggestion["CustomerID"] is None
    assert suggestion["Country"] is None


def test_suggest_mapping_no_matches():
    suggestion = suggest_mapping(["foo", "bar"])
    assert set(suggestion.values()) == {None}
    assert set(suggestion) == set(UCI_COLUMNS)


def test_suggest_mapping_never_claims_a_column_twice():
    # "Product" is an alias for StockCode; it must not also land on Description.
    suggestion = suggest_mapping(["Product", "Price"])
    claimed = [col for col in suggestion.values() if col is not None]
    assert len(claimed) == len(set(claimed))


# --- validate_mapping ------------------------------------------------------

def _full_mapping(**overrides):
    mapping = {col: col for col in UCI_COLUMNS}
    mapping.update(overrides)
    return mapping


def test_validate_mapping_ok():
    assert validate_mapping(_full_mapping()) == []


def test_validate_mapping_optional_columns_may_be_unmapped():
    mapping = _full_mapping(Description=None, CustomerID=None, Country=None)
    assert validate_mapping(mapping) == []


@pytest.mark.parametrize("required", ["InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice"])
def test_validate_mapping_missing_required(required):
    errors = validate_mapping(_full_mapping(**{required: None}))
    assert any(required in error for error in errors)


def test_validate_mapping_duplicate_column():
    errors = validate_mapping(_full_mapping(StockCode="InvoiceNo"))
    assert any("InvoiceNo" in error for error in errors)


# --- read_transaction_file -------------------------------------------------

def test_read_transaction_file_csv_bytes():
    payload = b"InvoiceNo,StockCode,Quantity\n1,A,2\n2,B,3\n"
    df = read_transaction_file(payload, ".csv")
    assert list(df.columns) == ["InvoiceNo", "StockCode", "Quantity"]
    assert len(df) == 2


def test_read_transaction_file_csv_file_like():
    df = read_transaction_file(io.BytesIO(b"a,b\n1,2\n"), "csv")
    assert list(df.columns) == ["a", "b"]


def test_read_transaction_file_excel_bytes():
    expected = pd.DataFrame({"InvoiceNo": ["1"], "StockCode": ["A"]})
    buffer = io.BytesIO()
    expected.to_excel(buffer, index=False)
    df = read_transaction_file(buffer.getvalue(), ".xlsx")
    assert list(df.columns) == ["InvoiceNo", "StockCode"]
    assert df.iloc[0]["StockCode"] == "A"


def test_read_transaction_file_unsupported_extension():
    with pytest.raises(ValueError, match="Unsupported"):
        read_transaction_file(b"x", ".parquet")


# --- AppTest smoke test (S1 acceptance criteria) ---------------------------

def test_app_runs_with_uploader_and_threshold_sliders():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not at.exception, [str(e.value) for e in at.exception]

    # File uploader shell present (sidebar data source).
    assert len(at.file_uploader) == 1

    # Sidebar threshold sliders present with mining.py defaults.
    sliders = {s.label: s for s in at.sidebar.slider}
    assert {"Min Support", "Min Confidence", "Min Lift"} <= set(sliders)
    assert sliders["Min Support"].value == pytest.approx(0.02)
    assert sliders["Min Confidence"].value == pytest.approx(0.5)
    assert sliders["Min Lift"].value == pytest.approx(1.0)

    # Sliders are functional: changing one updates session_state thresholds.
    sliders["Min Support"].set_value(0.05).run()
    assert not at.exception
    assert at.session_state["thresholds"]["min_support"] == pytest.approx(0.05)

    # Five scaffold tabs render.
    assert [t.label for t in at.tabs] == [
        "Explore", "Rules", "Time Compare", "Recommend", "Evaluation",
    ]


def test_app_upload_and_mapping_flow():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not at.exception

    csv_bytes = (
        b"Invoice Number,SKU,Qty,Date,Price\n"
        b"1001,A,2,2024-01-01,9.99\n"
        b"1001,B,1,2024-01-01,4.50\n"
        b"1002,A,3,2024-01-02,9.99\n"
    )
    at.file_uploader[0].set_value(("retail.csv", csv_bytes, "text/csv")).run()
    assert not at.exception

    # Suggested mapping is valid, so Apply is enabled and stores mapped_df.
    at.button[0].click().run()
    assert not at.exception
    mapped = at.session_state["mapped_df"]
    # Order follows data_loading.REQUIRED_COLUMNS (Likhith's contract).
    assert list(mapped.columns) == [
        "InvoiceNo", "StockCode", "InvoiceDate", "Quantity", "UnitPrice",
    ]
    assert mapped.iloc[0]["StockCode"] == "A"
    assert len(mapped) == 3


def test_not_mapped_constant_is_the_placeholder():
    assert NOT_MAPPED.startswith("—")
