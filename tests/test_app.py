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
    DISPLAY_LABELED_COLUMNS,
    DISPLAY_RULE_COLUMNS,
    DISPLAY_SUGGESTION_COLUMNS,
    LIFECYCLE_ORDER,
    NOT_MAPPED,
    SALES_OVER_TIME_COLUMNS,
    TOP_PRODUCTS_COLUMNS,
    basket_size_chart,
    basket_sizes,
    build_label_map,
    build_recommendations,
    date_bounds,
    evaluation_counts,
    format_evaluation_details_for_display,
    format_labeled_rules_for_display,
    format_rules_for_display,
    format_suggestions_for_display,
    hit_rate_chart,
    lifecycle_chart,
    lifecycle_counts,
    load_precomputed_time_comparison,
    load_precomputed_rules_for_ui,
    mine_rules_for_ui,
    popularity_map,
    precomputed_rules_available,
    read_transaction_file,
    run_evaluation,
    run_time_comparison,
    sales_over_time,
    sales_over_time_chart,
    suggest_mapping,
    top_products,
    top_products_chart,
    validate_mapping,
)

UCI_COLUMNS = [
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country",
]


def _click_apply_mapping(at):
    """Click Apply by label (S7: the sidebar Mine button precedes it)."""
    button = next(b for b in at.button if b.label == "Apply column mapping")
    button.click().run()
    assert not at.exception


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
    _click_apply_mapping(at)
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


# --- Explore aggregates (S2) ----------------------------------------------

def make_explore_df() -> pd.DataFrame:
    """Small cleaned-like fixture with hand-computable aggregates."""
    return pd.DataFrame(
        {
            "InvoiceNo": ["1", "1", "2", "2", "3"],
            "StockCode": ["A", "B", "A", "C", "A"],
            "Description": ["Apple", "Banana", "Apple", "Cherry", "Apple"],
            "Quantity": [2, 1, 1, 3, 1],
            "InvoiceDate": [
                "2024-01-01 09:00:00",
                "2024-01-01 09:00:00",
                "2024-01-02 10:00:00",
                "2024-01-02 10:00:00",
                "2024-01-02 11:00:00",
            ],
            "UnitPrice": [10.0, 5.0, 10.0, 2.0, 10.0],
        }
    )


def test_top_products_ranking_and_metrics():
    top = top_products(make_explore_df())
    assert list(top.columns) == list(TOP_PRODUCTS_COLUMNS)
    # A: qty 4, revenue 40, 3 baskets; C: qty 3, revenue 6; B: qty 1, revenue 5
    assert list(top["StockCode"]) == ["A", "C", "B"]
    first = top.iloc[0]
    assert first["quantity_sold"] == 4
    assert first["revenue"] == pytest.approx(40.0)
    assert first["baskets"] == 3
    assert first["lines"] == 3
    assert first["label"] == "Apple (A)"


def test_top_products_limit():
    top = top_products(make_explore_df(), n=2)
    assert list(top["StockCode"]) == ["A", "C"]


def test_top_products_without_description_column():
    top = top_products(make_explore_df().drop(columns=["Description"]))
    assert list(top["label"]) == ["A", "C", "B"]
    assert (top["Description"] == "").all()


def test_top_products_empty_input():
    empty = make_explore_df().iloc[0:0]
    top = top_products(empty)
    assert top.empty
    assert list(top.columns) == list(TOP_PRODUCTS_COLUMNS)


def test_basket_sizes_counts_distinct_products_per_invoice():
    sizes = basket_sizes(make_explore_df())
    # Invoice 1: {A, B} = 2; invoice 2: {A, C} = 2; invoice 3: {A} = 1
    assert sizes.to_dict() == {"1": 2, "2": 2, "3": 1}
    assert sizes.value_counts().sort_index().to_dict() == {1: 1, 2: 2}


def test_basket_sizes_empty_input():
    assert basket_sizes(make_explore_df().iloc[0:0]).empty


def test_sales_over_time_daily_totals():
    sales = sales_over_time(make_explore_df())
    assert list(sales.columns) == list(SALES_OVER_TIME_COLUMNS)
    assert list(sales["date"].dt.strftime("%Y-%m-%d")) == ["2024-01-01", "2024-01-02"]
    # Day 1: revenue 20 + 5 = 25, 1 invoice, qty 3. Day 2: 10 + 6 + 10 = 26, 2 invoices, qty 5.
    assert list(sales["revenue"]) == pytest.approx([25.0, 26.0])
    assert list(sales["invoices"]) == [1, 2]
    assert list(sales["quantity"]) == [3, 5]


def test_sales_over_time_unparseable_dates():
    df = make_explore_df()
    df["InvoiceDate"] = "not-a-date"
    sales = sales_over_time(df)
    assert sales.empty
    assert list(sales.columns) == list(SALES_OVER_TIME_COLUMNS)


def test_date_bounds():
    assert date_bounds(make_explore_df()) == ("2024-01-01", "2024-01-02")
    assert date_bounds(make_explore_df().iloc[0:0]) == ("—", "—")


def test_explore_chart_builders_produce_traces():
    df = make_explore_df()
    top_fig = top_products_chart(top_products(df))
    assert len(top_fig.data) == 1
    # Ascending x so the largest bar renders on top of the horizontal chart.
    assert list(top_fig.data[0].x) == [1, 3, 4]

    basket_fig = basket_size_chart(basket_sizes(df))
    assert len(basket_fig.data) == 1
    assert list(basket_fig.data[0].x) == [1, 2]
    assert list(basket_fig.data[0].y) == [1, 2]

    sales_fig = sales_over_time_chart(sales_over_time(df))
    assert len(sales_fig.data) == 1
    assert list(sales_fig.data[0].y) == pytest.approx([25.0, 26.0])


def test_app_explore_tab_after_upload_and_mapping():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    assert not at.exception

    csv_bytes = (
        b"Invoice Number,SKU,Product Name,Qty,Date,Price\n"
        b"1001,A,Apple,2,2024-01-01,10.0\n"
        b"1001,B,Banana,1,2024-01-01,5.0\n"
        b"1002,A,Apple,1,2024-01-02,10.0\n"
    )
    at.file_uploader[0].set_value(("retail.csv", csv_bytes, "text/csv")).run()
    assert not at.exception
    _click_apply_mapping(at)
    assert not at.exception

    # Explore tab cleaned the mapped data and stored it for later tabs.
    cleaned = at.session_state["cleaned_df"]
    assert len(cleaned) == 3
    assert at.session_state["cleaning_report"]["after_rows"] == 3

    metric_labels = {m.label for m in at.metric}
    assert {"Cleaned rows", "Invoices", "Products", "Date range"} <= metric_labels


# --- Rules-tab helpers (S3) -------------------------------------------------

def test_mine_rules_for_ui_on_fixture():
    rules, info = mine_rules_for_ui(
        make_explore_df(),
        min_support=0.1, min_confidence=0.5, min_lift=1.0, max_len=3,
        min_product_frequency=1,
    )
    # Baskets {A,B}, {A,C}, {A}: only B->A and C->A reach confidence 1.0.
    pairs = {
        (tuple(rule["antecedent"]), tuple(rule["consequent"]))
        for rule in rules.to_dict("records")
    }
    assert pairs == {(("B",), ("A",)), (("C",), ("A",))}
    assert info["baskets"] == 3
    assert info["products_before"] == 3
    assert info["products_after"] == 3
    assert info["runtime_s"] >= 0
    assert list(rules.columns) == [
        "rule_id", "antecedent", "consequent", "support", "confidence", "lift",
    ]


def test_mine_rules_for_ui_all_products_filtered_out():
    rules, info = mine_rules_for_ui(
        make_explore_df(),
        min_support=0.1, min_confidence=0.5, min_lift=1.0, max_len=3,
        min_product_frequency=999,
    )
    assert rules.empty
    assert info["products_after"] == 0
    assert info["products_before"] == 3


def test_mine_rules_for_ui_empty_input():
    rules, info = mine_rules_for_ui(
        make_explore_df().iloc[0:0],
        min_support=0.1, min_confidence=0.5, min_lift=1.0, max_len=3,
        min_product_frequency=1,
    )
    assert rules.empty
    assert info["baskets"] == 0


def test_build_label_map():
    assert build_label_map(make_explore_df()) == {
        "A": "Apple", "B": "Banana", "C": "Cherry",
    }
    assert build_label_map(make_explore_df().drop(columns=["Description"])) == {}


def test_mine_rules_for_ui_numeric_stockcodes():
    """Regression: Excel files can yield int/float StockCodes; mining must not crash."""
    df = make_explore_df()
    code_map = {"A": 71053, "B": "85123A", "C": 22423.0}
    df["StockCode"] = df["StockCode"].map(code_map)

    rules, _info = mine_rules_for_ui(
        df,
        min_support=0.1, min_confidence=0.5, min_lift=1.0, max_len=3,
        min_product_frequency=1,
    )
    pairs = {
        (tuple(rule["antecedent"]), tuple(rule["consequent"]))
        for rule in rules.to_dict("records")
    }
    # B->A and C->A become 85123A->71053 and 22423->71053 (no "22423.0").
    assert pairs == {(("85123A",), ("71053",)), (("22423",), ("71053",))}
    assert all(
        isinstance(code, str)
        for rule in rules.to_dict("records")
        for code in [*rule["antecedent"], *rule["consequent"]]
    )
    assert build_label_map(df)["71053"] == "Apple"
    assert "22423.0" not in build_label_map(df)


def test_format_rules_for_display():
    rules = pd.DataFrame(
        {
            "rule_id": ["R-x"],
            "antecedent": [["B", "A"]],
            "consequent": [["C"]],
            "support": [1 / 3],
            "confidence": [0.99999],
            "lift": [2.0],
        }
    )
    display = format_rules_for_display(rules, {"A": "Apple", "B": "Banana"})
    assert list(display.columns) == list(DISPLAY_RULE_COLUMNS)
    row = display.iloc[0]
    assert row["Rule ID"] == "R-x"
    assert row["Antecedent"] == "Banana (B), Apple (A)"
    assert row["Consequent"] == "C"  # no label mapped -> StockCode alone
    assert row["Support"] == pytest.approx(0.3333)
    assert row["Confidence"] == pytest.approx(1.0)

    empty = format_rules_for_display(rules.iloc[0:0])
    assert empty.empty
    assert list(empty.columns) == list(DISPLAY_RULE_COLUMNS)


def test_app_rules_tab_mines_rules_after_mapping():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    assert not at.exception

    csv_bytes = (
        b"Invoice Number,SKU,Product Name,Qty,Date,Price\n"
        b"1001,A,Apple,2,2024-01-01,10.0\n"
        b"1001,B,Banana,1,2024-01-01,5.0\n"
        b"1002,A,Apple,1,2024-01-02,10.0\n"
    )
    at.file_uploader[0].set_value(("retail.csv", csv_bytes, "text/csv")).run()
    _click_apply_mapping(at)  # Apply column mapping
    assert not at.exception

    # Small demo file: lower the frequency filter so products survive.
    freq_input = next(
        (n for n in at.number_input if getattr(n, "key", "") == "rules_min_product_frequency"),
        at.number_input[-1],
    )
    freq_input.set_value(1).run()
    assert not at.exception

    mine_button = next(b for b in at.button if b.label == "Mine rules")
    mine_button.click().run()
    assert not at.exception

    rules = at.session_state["rules_df"]
    # Baskets {A,B} and {A}: A->B (conf 0.5) and B->A (conf 1.0), lift 1.0.
    pairs = {
        (tuple(rule["antecedent"]), tuple(rule["consequent"]))
        for rule in rules.to_dict("records")
    }
    assert pairs == {(("A",), ("B",)), (("B",), ("A",))}
    assert at.session_state["rules_info"]["baskets"] == 2
    assert "Rules found" in {m.label for m in at.metric}


# --- Time Compare helpers (S4) ----------------------------------------------

TC_PARAMS = dict(
    n_windows=2, min_baskets=1, min_support=0.1,
    min_confidence=0.5, min_lift=1.0, max_len=3, min_product_frequency=1,
)


def _lifecycle_by_pair(labeled: pd.DataFrame) -> dict:
    return {
        (tuple(row["antecedent"]), tuple(row["consequent"])): row["lifecycle"]
        for row in labeled.to_dict("records")
    }


def test_run_time_comparison_on_fixture():
    windows, labeled, info = run_time_comparison(make_explore_df(), **TC_PARAMS)
    # Window 1 (invoice 1: A,B): A->B, B->A. Window 2 (invoices 2,3: A,C / A): C->A, A->C.
    assert _lifecycle_by_pair(labeled) == {
        (("A",), ("B",)): "fading",
        (("B",), ("A",)): "fading",
        (("A",), ("C",)): "emerging",
        (("C",), ("A",)): "emerging",
    }
    assert lifecycle_counts(labeled) == {
        "stable": 0, "emerging": 2, "fading": 2, "seasonal": 0,
    }
    assert info["included_windows"] == 2
    assert info["total_windows"] == 2
    assert info["per_window_rules"] == 4
    assert list(windows["window"]) == ["W01", "W02"]


def test_run_time_comparison_numeric_stockcodes():
    df = make_explore_df()
    df["StockCode"] = df["StockCode"].map({"A": 71053, "B": "85123A", "C": 22423.0})
    _windows, labeled, _info = run_time_comparison(df, **TC_PARAMS)
    pairs = _lifecycle_by_pair(labeled)
    assert pairs[(("85123A",), ("71053",))] == "fading"
    assert pairs[(("22423",), ("71053",))] == "emerging"
    assert all(
        isinstance(code, str) and not code.endswith(".0")
        for pair in pairs
        for side in pair
        for code in side
    )


def test_run_time_comparison_unparseable_dates_raise():
    df = make_explore_df()
    df["InvoiceDate"] = "not-a-date"
    with pytest.raises(ValueError, match="unparseable"):
        run_time_comparison(df, **TC_PARAMS)


def test_run_time_comparison_no_included_windows():
    params = {**TC_PARAMS, "min_baskets": 999}
    windows, labeled, info = run_time_comparison(make_explore_df(), **params)
    assert not windows["included"].any()
    assert labeled.empty
    assert "lifecycle" in labeled.columns
    assert info["included_windows"] == 0


def test_lifecycle_counts_zero_fill_and_chart():
    manual = pd.DataFrame({"lifecycle": ["seasonal", "seasonal", "stable"]})
    counts = lifecycle_counts(manual)
    assert counts == {"stable": 1, "emerging": 0, "fading": 0, "seasonal": 2}
    assert list(counts) == list(LIFECYCLE_ORDER)
    assert lifecycle_counts(pd.DataFrame()) == {label: 0 for label in LIFECYCLE_ORDER}

    fig = lifecycle_chart(counts)
    assert len(fig.data) == 1
    assert list(fig.data[0].y) == [1, 0, 0, 2]


def test_format_labeled_rules_for_display():
    labeled = pd.DataFrame(
        {
            "rule_id": ["R-1", "R-2"],
            "antecedent": [["A"], ["B"]],
            "consequent": [["C"], ["A"]],
            "lifecycle": ["stable", "seasonal"],
            "appearances": [2, 1],
            "windows_present": [["W01", "W02"], ["W02"]],
            "mean_support": [0.5, 1 / 3],
            "mean_confidence": [0.75, 1.0],
            "mean_lift": [2.0, 1.5],
            "max_lift": [2.5, 1.5],
        }
    )
    labels = {"A": "Apple", "B": "Banana"}
    display = format_labeled_rules_for_display(labeled, labels)
    assert list(display.columns) == list(DISPLAY_LABELED_COLUMNS)
    assert display.iloc[0]["Antecedent"] == "Apple (A)"
    assert display.iloc[0]["Windows present"] == "W01, W02"
    assert display.iloc[1]["Mean support"] == pytest.approx(0.3333)

    seasonal_only = format_labeled_rules_for_display(labeled, labels, "seasonal")
    assert list(seasonal_only["Rule ID"]) == ["R-2"]

    empty = format_labeled_rules_for_display(labeled.iloc[0:0])
    assert empty.empty
    assert list(empty.columns) == list(DISPLAY_LABELED_COLUMNS)


def _set_number_input(at, key, value):
    widget = next(n for n in at.number_input if getattr(n, "key", "") == key)
    widget.set_value(value).run()
    assert not at.exception


def test_app_time_compare_tab_after_mapping():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    assert not at.exception

    csv_bytes = (
        b"Invoice Number,SKU,Product Name,Qty,Date,Price\n"
        b"1001,A,Apple,1,2024-01-01,10.0\n"
        b"1001,B,Banana,1,2024-01-01,5.0\n"
        b"1002,A,Apple,1,2024-01-05,10.0\n"
        b"1002,B,Banana,1,2024-01-05,5.0\n"
        b"1003,A,Apple,1,2024-02-01,10.0\n"
        b"1003,C,Cherry,1,2024-02-01,2.0\n"
        b"1004,A,Apple,1,2024-02-05,10.0\n"
        b"1004,C,Cherry,1,2024-02-05,2.0\n"
    )
    at.file_uploader[0].set_value(("retail.csv", csv_bytes, "text/csv")).run()
    _click_apply_mapping(at)  # Apply column mapping
    assert not at.exception

    _set_number_input(at, "tc_n_windows", 2)
    _set_number_input(at, "tc_min_baskets", 1)
    _set_number_input(at, "tc_min_product_frequency", 1)

    run_button = next(b for b in at.button if b.label == "Run time comparison")
    run_button.click().run()
    assert not at.exception

    labeled = at.session_state["tc_labeled_rules"]
    assert _lifecycle_by_pair(labeled) == {
        (("A",), ("B",)): "fading",
        (("B",), ("A",)): "fading",
        (("A",), ("C",)): "emerging",
        (("C",), ("A",)): "emerging",
    }
    assert at.session_state["tc_info"]["included_windows"] == 2
    assert {"Stable", "Emerging", "Fading", "Seasonal"} <= {m.label for m in at.metric}


# --- Recommend-tab helpers (S5) ---------------------------------------------

def _manual_rules_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "rule_id": ["R-B-A"],
            "antecedent": [["B"]],
            "consequent": [["A"]],
            "support": [0.3333],
            "confidence": [1.0],
            "lift": [1.0],
        }
    )


def test_popularity_map_counts_baskets():
    # Fixture baskets: A in invoices 1,2,3; B in 1; C in 2.
    assert popularity_map(make_explore_df()) == {"A": 3.0, "B": 1.0, "C": 1.0}
    assert popularity_map(make_explore_df().iloc[0:0]) == {}

    df = make_explore_df()
    df["StockCode"] = df["StockCode"].map({"A": 71053, "B": "85123A", "C": 22423.0})
    pop = popularity_map(df)
    assert pop["71053"] == 3.0
    assert "22423.0" not in pop and "22423" in pop


def test_build_recommendations_rule_path():
    rules, _info = mine_rules_for_ui(
        make_explore_df(),
        min_support=0.1, min_confidence=0.5, min_lift=1.0, max_len=3,
        min_product_frequency=1,
    )
    result = build_recommendations(make_explore_df(), rules, ["B"], k=5)
    assert result["fallback_used"] is False
    assert [s["product"] for s in result["suggestions"]] == ["A"]
    explanation = result["suggestions"][0]["explanation"]
    assert explanation.startswith("Because B are in your cart")
    assert "Lift: 1.00" in explanation


def test_build_recommendations_fallback_when_no_rule_matches():
    result = build_recommendations(make_explore_df(), _manual_rules_df(), ["C"], k=2)
    assert result["fallback_used"] is True
    # Popularity order: A (3 baskets) then B/C tie broken by product code.
    assert [s["product"] for s in result["suggestions"]] == ["A", "B"]
    first = result["suggestions"][0]
    assert first["explanation"] == "Popular item: A."
    assert first["rule_id"] == ""


def test_build_recommendations_empty_cart_uses_fallback():
    result = build_recommendations(make_explore_df(), None, [], k=1)
    assert result["fallback_used"] is True
    assert result["suggestions"][0]["product"] == "A"


def test_format_suggestions_for_display():
    result = {
        "suggestions": [
            {
                "product": "A", "rank": 1, "rule_id": "R-B-A",
                "antecedent": ["B"], "consequent": ["A"],
                "support": 1 / 3, "confidence": 1.0, "lift": 1.0,
                "explanation": "Because B are in your cart, we suggest A. "
                               "Support: 0.333, Confidence: 1.000, Lift: 1.00.",
            },
            {
                "product": "C", "rank": 2, "rule_id": "",
                "antecedent": [], "consequent": ["C"],
                "support": 0.0, "confidence": 0.0, "lift": 0.0,
                "explanation": "Popular item: C.",
            },
        ],
        "fallback_used": False,
    }
    display = format_suggestions_for_display(result, {"A": "Apple"})
    assert list(display.columns) == list(DISPLAY_SUGGESTION_COLUMNS)
    assert display.iloc[0]["Suggested product"] == "Apple (A)"
    assert display.iloc[0]["Support"] == pytest.approx(0.3333)
    # Fallback placeholders must not masquerade as measured 0.0 metrics.
    assert display.iloc[1]["Support"] == "—"
    assert display.iloc[1]["Rule ID"] == "—"

    empty = format_suggestions_for_display({"suggestions": []})
    assert empty.empty
    assert list(empty.columns) == list(DISPLAY_SUGGESTION_COLUMNS)


def test_app_recommend_tab_rule_and_fallback_paths():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    assert not at.exception

    csv_bytes = (
        b"Invoice Number,SKU,Product Name,Qty,Date,Price\n"
        b"1001,A,Apple,1,2024-01-01,10.0\n"
        b"1001,B,Banana,1,2024-01-01,5.0\n"
        b"1002,A,Apple,1,2024-01-02,10.0\n"
        b"1003,C,Cherry,1,2024-01-03,2.0\n"
    )
    at.file_uploader[0].set_value(("retail.csv", csv_bytes, "text/csv")).run()
    _click_apply_mapping(at)  # Apply column mapping
    assert not at.exception

    _set_number_input(at, "rules_min_product_frequency", 1)
    mine_button = next(b for b in at.button if b.label == "Mine rules")
    mine_button.click().run()
    assert not at.exception

    def set_cart_and_recommend(codes):
        cart_widget = next(
            m for m in at.multiselect if getattr(m, "key", "") == "rec_cart"
        )
        cart_widget.set_value(codes).run()
        assert not at.exception
        recommend_button = next(b for b in at.button if b.label == "Recommend")
        recommend_button.click().run()
        assert not at.exception

    # Rule path: cart A matches mined A->B.
    set_cart_and_recommend(["A"])
    result = at.session_state["rec_result"]
    assert result["fallback_used"] is False
    assert result["suggestions"][0]["product"] == "B"
    assert result["suggestions"][0]["explanation"].startswith(
        "Because A are in your cart"
    )

    # Fallback path: cart C matches no rule -> most popular (A, 2 baskets).
    set_cart_and_recommend(["C"])
    result = at.session_state["rec_result"]
    assert result["fallback_used"] is True
    assert result["suggestions"][0]["product"] == "A"
    assert {"Suggestions", "Source"} <= {m.label for m in at.metric}


# --- Evaluation-tab helpers (S6) --------------------------------------------

def make_eval_df() -> pd.DataFrame:
    """Train (Jan): T1/T2 = {A,B}, T3 = {A,C}. Test (Feb): E1 = {A,B}, E2 = {A,C}."""
    rows = [
        ("T1", "A", "Apple", "2024-01-01 09:00:00", 10.0),
        ("T1", "B", "Banana", "2024-01-01 09:00:00", 5.0),
        ("T2", "A", "Apple", "2024-01-02 09:00:00", 10.0),
        ("T2", "B", "Banana", "2024-01-02 09:00:00", 5.0),
        ("T3", "A", "Apple", "2024-01-03 09:00:00", 10.0),
        ("T3", "C", "Cherry", "2024-01-03 09:00:00", 2.0),
        ("E1", "A", "Apple", "2024-02-01 09:00:00", 10.0),
        ("E1", "B", "Banana", "2024-02-01 09:00:00", 5.0),
        ("E2", "A", "Apple", "2024-02-02 09:00:00", 10.0),
        ("E2", "C", "Cherry", "2024-02-02 09:00:00", 2.0),
    ]
    return pd.DataFrame(
        {
            "InvoiceNo": [r[0] for r in rows],
            "StockCode": [r[1] for r in rows],
            "Description": [r[2] for r in rows],
            "Quantity": [1] * len(rows),
            "InvoiceDate": [r[3] for r in rows],
            "UnitPrice": [r[4] for r in rows],
        }
    )


EVAL_PARAMS = dict(
    train_fraction=0.5, k=1, min_support=0.1, min_confidence=0.5,
    min_lift=1.0, max_len=3, min_product_frequency=1,
)


def test_run_evaluation_on_fixture():
    result, info = run_evaluation(make_eval_df(), **EVAL_PARAMS)
    # 4 leave-one-out cases; only hiding C from {A,C} misses (both methods).
    assert result.hit_rate_at_k == pytest.approx(0.75)
    assert result.baseline_hit_rate_at_k == pytest.approx(0.75)
    assert evaluation_counts(result) == {
        "eligible_baskets": 2, "cases": 4, "hits": 3, "baseline_hits": 3,
    }
    # Train rules: A->B, B->A, C->A (A->C confidence 1/3 is filtered out).
    assert info["train_rules"] == 3
    assert info["train_rows"] == 6
    assert info["test_rows"] == 4


def test_run_evaluation_numeric_stockcodes():
    df = make_eval_df()
    df["StockCode"] = df["StockCode"].map({"A": 71053, "B": "85123A", "C": 22423.0})
    result, _info = run_evaluation(df, **EVAL_PARAMS)
    assert result.hit_rate_at_k == pytest.approx(0.75)
    hidden = {d["hidden_item"] for d in result.details}
    assert hidden == {"71053", "85123A", "22423"}


def test_run_evaluation_unparseable_dates_raise():
    df = make_eval_df()
    df["InvoiceDate"] = "not-a-date"
    with pytest.raises(ValueError, match="unparseable"):
        run_evaluation(df, **EVAL_PARAMS)


def test_hit_rate_chart_and_details_display():
    result, _info = run_evaluation(make_eval_df(), **EVAL_PARAMS)

    fig = hit_rate_chart(result)
    assert len(fig.data) == 1
    assert list(fig.data[0].y) == pytest.approx([0.75, 0.75])

    labels = {"A": "Apple", "B": "Banana", "C": "Cherry"}
    display = format_evaluation_details_for_display(result, labels, limit=2)
    assert len(display) == 2
    assert display.iloc[0]["Invoice"] == "E1"
    assert display.iloc[0]["Hidden item"] == "Apple (A)"
    assert display.iloc[0]["Rule hit"] == "Yes"

    full = format_evaluation_details_for_display(result, labels)
    assert len(full) == 4
    assert set(full["Rule hit"]) == {"Yes", "No"}


def _set_slider(at, key, value):
    widget = next(s for s in at.slider if getattr(s, "key", "") == key)
    widget.set_value(value).run()
    assert not at.exception


def test_app_evaluation_tab_after_mapping():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    assert not at.exception

    csv_bytes = (
        b"Invoice Number,SKU,Product Name,Qty,Date,Price\n"
        b"T1,A,Apple,1,2024-01-01,10.0\n"
        b"T1,B,Banana,1,2024-01-01,5.0\n"
        b"T2,A,Apple,1,2024-01-02,10.0\n"
        b"T2,B,Banana,1,2024-01-02,5.0\n"
        b"T3,A,Apple,1,2024-01-03,10.0\n"
        b"T3,C,Cherry,1,2024-01-03,2.0\n"
        b"E1,A,Apple,1,2024-02-01,10.0\n"
        b"E1,B,Banana,1,2024-02-01,5.0\n"
        b"E2,A,Apple,1,2024-02-02,10.0\n"
        b"E2,C,Cherry,1,2024-02-02,2.0\n"
    )
    at.file_uploader[0].set_value(("retail.csv", csv_bytes, "text/csv")).run()
    _click_apply_mapping(at)  # Apply column mapping
    assert not at.exception

    _set_slider(at, "eval_train_fraction", 0.5)
    _set_slider(at, "eval_k", 1)
    _set_number_input(at, "eval_min_product_frequency", 1)

    run_button = next(b for b in at.button if b.label == "Run evaluation")
    run_button.click().run()
    assert not at.exception

    result = at.session_state["eval_result"]
    assert result.hit_rate_at_k == pytest.approx(0.75)
    assert result.baseline_hit_rate_at_k == pytest.approx(0.75)
    assert result.n_eligible_baskets == 2
    assert at.session_state["eval_info"]["train_rules"] == 3
    assert {"Hit rate @ 1", "Baseline hit rate @ 1",
            "Eligible test baskets", "Leave-one-out cases"} <= {m.label for m in at.metric}


def test_app_precomputed_store_loads_without_mining(monkeypatch, tmp_path):
    assert precomputed_rules_available()
    assert not precomputed_rules_available(tmp_path / "missing.json")

    def fail_mining(*args, **kwargs):
        raise AssertionError("the Time Compare UI must load the P7 cache")

    monkeypatch.setattr("src.time_compare.mine_window_rules", fail_mining)

    store = load_precomputed_rules_for_ui()
    assert len(store.windows) == 12
    assert len(store.per_window_rules) == 2_046
    assert len(store.matched_rules) == 1_286
    assert store.metadata["schema_version"] == 1
    assert set(store.matched_rules["lifecycle"]) <= {
        "stable",
        "emerging",
        "fading",
        "seasonal",
    }


# --- Full-dashboard integration (S7) -----------------------------------------
#
# S7 acceptance: all 5 tabs connected to one shared cleaned dataset, caching
# active on the expensive steps, and lazy mining (nothing mines on load or
# on mapping — only the sidebar Mine / per-tab run buttons trigger work).

S7_CSV = (
    b"Invoice Number,SKU,Product Name,Qty,Date,Price\n"
    b"1001,A,Apple,1,2024-01-01,10.0\n"
    b"1001,B,Banana,1,2024-01-01,5.0\n"
    b"1002,A,Apple,1,2024-01-02,10.0\n"
)


def _upload_and_apply(at, csv_bytes=S7_CSV, name="retail.csv"):
    at.file_uploader[0].set_value((name, csv_bytes, "text/csv")).run()
    assert not at.exception
    _click_apply_mapping(at)


def test_app_s7_lazy_no_mining_until_sidebar_mine():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    assert not at.exception
    assert [t.label for t in at.tabs] == [
        "Explore", "Rules", "Time Compare", "Recommend", "Evaluation",
    ]
    # Lazy: a fresh load has mined/evaluated nothing.
    for key in ("rules_df", "tc_labeled_rules", "rec_result", "eval_result"):
        assert key not in at.session_state

    _upload_and_apply(at)
    # Mapping cleans once (main sync) but still mines nothing.
    assert len(at.session_state["cleaned_df"]) == 3
    assert at.session_state["data_fingerprint"]
    for key in ("rules_df", "tc_labeled_rules", "rec_result", "eval_result"):
        assert key not in at.session_state

    _set_number_input(at, "rules_min_product_frequency", 1)
    mine_button = next(b for b in at.button if b.label == "Mine")
    mine_button.click().run()
    assert not at.exception

    rules = at.session_state["rules_df"]
    pairs = {
        (tuple(rule["antecedent"]), tuple(rule["consequent"]))
        for rule in rules.to_dict("records")
    }
    assert pairs == {(("A",), ("B",)), (("B",), ("A",))}

    # Connected: the Recommend tab now uses these rules without re-mining.
    cart_widget = next(
        m for m in at.multiselect if getattr(m, "key", "") == "rec_cart"
    )
    cart_widget.set_value(["A"]).run()
    assert not at.exception
    recommend_button = next(b for b in at.button if b.label == "Recommend")
    recommend_button.click().run()
    assert not at.exception
    result = at.session_state["rec_result"]
    assert result["fallback_used"] is False
    assert result["suggestions"][0]["product"] == "B"


def test_app_s7_sidebar_mine_without_data_is_safe():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not at.exception
    mine_button = next(b for b in at.button if b.label == "Mine")
    mine_button.click().run()
    assert not at.exception
    assert "rules_df" not in at.session_state
    assert at.sidebar.warning, "Mine with no data must warn, not crash/mine"


def test_app_s7_new_file_invalidates_downstream_results():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    _upload_and_apply(at)
    _set_number_input(at, "rules_min_product_frequency", 1)
    mine_button = next(b for b in at.button if b.label == "Mine rules")
    mine_button.click().run()
    assert not at.exception
    assert len(at.session_state["rules_df"]) == 2

    other_csv = (
        b"Invoice Number,SKU,Product Name,Qty,Date,Price\n"
        b"2001,C,Cherry,1,2024-03-01,2.0\n"
        b"2001,D,Date,1,2024-03-01,3.0\n"
    )
    at.file_uploader[0].set_value(("other.csv", other_csv, "text/csv")).run()
    assert not at.exception
    # New file selected (mapping not applied yet): previous file's mined
    # rules and cleaned data must not leak into the tabs.
    assert "rules_df" not in at.session_state
    assert "cleaned_df" not in at.session_state

    _click_apply_mapping(at)
    cleaned = at.session_state["cleaned_df"]
    assert set(cleaned["StockCode"].astype(str)) == {"C", "D"}
    assert "rules_df" not in at.session_state  # still lazy after re-mapping


def test_app_s7_precomputed_time_compare_without_upload():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    assert not at.exception
    # No upload at all: the P7 snapshot path must be reachable.
    assert "cleaned_df" not in at.session_state
    checkbox = next(
        c for c in at.checkbox if getattr(c, "key", "") == "tc_use_precomputed"
    )
    checkbox.set_value(True).run()
    assert not at.exception
    run_button = next(b for b in at.button if b.label == "Run time comparison")
    run_button.click().run()
    assert not at.exception

    labeled = at.session_state["tc_labeled_rules"]
    info = at.session_state["tc_info"]
    assert info["source"] == "precomputed"
    assert info["store_source"]
    assert len(labeled) == 1_286
    assert lifecycle_counts(labeled) == {
        "stable": 5, "emerging": 89, "fading": 57, "seasonal": 1_135,
    }
    assert info["per_window_rules"] == 2_046


def test_load_precomputed_time_comparison_info_shape():
    windows, labeled, info = load_precomputed_time_comparison()
    assert len(windows) == 12
    assert len(labeled) == 1_286
    # Same keys the live path produces, plus provenance.
    for key in (
        "n_windows", "min_baskets", "min_support", "min_confidence",
        "min_lift", "max_len", "min_product_frequency", "included_windows",
        "total_windows", "per_window_rules", "runtime_s",
    ):
        assert key in info
    assert info["min_support"] == pytest.approx(0.025)
    assert info["included_windows"] == 12


def test_s7_cached_wrappers_match_pure_helpers():
    from src.app import (
        _basket_sizes_cached,
        _label_map_cached,
        _popularity_cached,
        _sales_over_time_cached,
        _top_products_cached,
    )

    df = make_explore_df()
    assert _label_map_cached(df) == build_label_map(df)
    assert _popularity_cached(df) == popularity_map(df)
    pd.testing.assert_frame_equal(_top_products_cached(df), top_products(df))
    pd.testing.assert_series_equal(_basket_sizes_cached(df), basket_sizes(df))
    pd.testing.assert_frame_equal(
        _sales_over_time_cached(df), sales_over_time(df)
    )
    # Second calls hit the cache and return equal results.
    assert _label_map_cached(df) == build_label_map(df)


# --- Dashboard polish & session state (S8) -----------------------------------
#
# S8 acceptance: UI polished; state preserved across interactions. Covered
# here: consistent chart theme, pipeline status strip + sidebar guidance,
# preserved widget/results state across unrelated interactions, cart picks
# pruned when the dataset changes, cleaning failures surfaced without
# crashing, and CSV downloads on every result tab.

EVAL_CSV = (
    b"Invoice Number,SKU,Product Name,Qty,Date,Price\n"
    b"T1,A,Apple,1,2024-01-01,10.0\n"
    b"T1,B,Banana,1,2024-01-01,5.0\n"
    b"T2,A,Apple,1,2024-01-02,10.0\n"
    b"T2,B,Banana,1,2024-01-02,5.0\n"
    b"T3,A,Apple,1,2024-01-03,10.0\n"
    b"T3,C,Cherry,1,2024-01-03,2.0\n"
    b"E1,A,Apple,1,2024-02-01,10.0\n"
    b"E1,B,Banana,1,2024-02-01,5.0\n"
    b"E2,A,Apple,1,2024-02-02,10.0\n"
    b"E2,C,Cherry,1,2024-02-02,2.0\n"
)


def test_plotly_theme_is_plotly_white():
    import plotly.io as pio

    assert pio.templates.default == "plotly_white"


def test_app_s8_status_strip_and_about_panel():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    _upload_and_apply(at)

    captions = [c.value for c in at.caption]
    assert any(
        "Source: retail.csv" in c
        and "3 cleaned rows" in c
        and "no static rules mined yet" in c
        for c in captions
    )
    # Sidebar Mine status reflects THIS run's sync, not the previous run's.
    sidebar_captions = [c.value for c in at.sidebar.caption]
    assert any("Data: ready (3 cleaned rows)" in c for c in sidebar_captions)

    sidebar_markdown = "\n".join(m.value for m in at.sidebar.markdown)
    assert "Honesty rule" in sidebar_markdown
    assert "How to use" not in sidebar_markdown  # expander title, not body
    assert "**1.** Upload a retail CSV/Excel" in sidebar_markdown

    _set_number_input(at, "rules_min_product_frequency", 1)
    mine_button = next(b for b in at.button if b.label == "Mine rules")
    mine_button.click().run()
    assert not at.exception
    captions = [c.value for c in at.caption]
    assert any("2 static rules mined" in c for c in captions)


def test_app_s8_state_preserved_across_interactions():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    _upload_and_apply(at)
    _set_number_input(at, "rules_min_product_frequency", 1)
    mine_button = next(b for b in at.button if b.label == "Mine rules")
    mine_button.click().run()
    assert not at.exception

    cart_widget = next(
        m for m in at.multiselect if getattr(m, "key", "") == "rec_cart"
    )
    cart_widget.set_value(["A"]).run()
    recommend_button = next(b for b in at.button if b.label == "Recommend")
    recommend_button.click().run()
    assert not at.exception
    assert at.session_state["rec_result"]["suggestions"][0]["product"] == "B"

    # An unrelated interaction (sidebar slider) reruns the whole script:
    # mined rules, cart selection and the recommendation must all survive.
    _set_slider(at, "thr_min_support", 0.05)
    assert at.session_state["thresholds"]["min_support"] == pytest.approx(0.05)
    assert len(at.session_state["rules_df"]) == 2
    assert at.session_state["rec_cart"] == ["A"]
    assert at.session_state["rec_result"]["suggestions"][0]["product"] == "B"
    assert len(at.session_state["cleaned_df"]) == 3


def test_app_s8_cart_pruned_when_data_changes():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    _upload_and_apply(at)
    cart_widget = next(
        m for m in at.multiselect if getattr(m, "key", "") == "rec_cart"
    )
    cart_widget.set_value(["A"]).run()
    assert not at.exception
    assert at.session_state["rec_cart"] == ["A"]

    other_csv = (
        b"Invoice Number,SKU,Product Name,Qty,Date,Price\n"
        b"2001,C,Cherry,1,2024-03-01,2.0\n"
        b"2001,D,Date,1,2024-03-01,3.0\n"
    )
    at.file_uploader[0].set_value(("other.csv", other_csv, "text/csv")).run()
    assert not at.exception
    _click_apply_mapping(at)

    cleaned = at.session_state["cleaned_df"]
    assert set(cleaned["StockCode"].astype(str)) == {"C", "D"}
    # "A" does not exist in the new data: the cart pick is pruned, no error.
    assert at.session_state["rec_cart"] == []


def test_app_s8_bad_numeric_types_do_not_crash():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    bad_csv = (
        b"Invoice Number,SKU,Product Name,Qty,Date,Price\n"
        b"3001,A,Apple,not-a-number,2024-01-01,10.0\n"
        b"3001,B,Banana,1,2024-01-01,5.0\n"
    )
    at.file_uploader[0].set_value(("retail.csv", bad_csv, "text/csv")).run()
    assert not at.exception
    _click_apply_mapping(at)

    # Cleaning failed cleanly: no cleaned data, mapping kept for a fix,
    # a visible error, and tabs fall back to their prompts (no traceback).
    assert "cleaned_df" not in at.session_state
    assert "mapped_df" in at.session_state
    assert "cleaning_error" in at.session_state
    assert any("Cleaning failed" in e.value for e in at.error)

    at.run()
    assert not at.exception


def test_app_s8_downloads_on_time_recommend_and_evaluation_tabs():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_PATH, default_timeout=120).run()
    _upload_and_apply(at, EVAL_CSV)

    # Time Compare (live path) -> labeled-rules download.
    _set_number_input(at, "tc_n_windows", 2)
    _set_number_input(at, "tc_min_baskets", 1)
    _set_number_input(at, "tc_min_product_frequency", 1)
    tc_button = next(b for b in at.button if b.label == "Run time comparison")
    tc_button.click().run()
    assert not at.exception
    assert "Download labeled rules (CSV)" in {d.label for d in at.download_button}

    # Evaluation -> per-case details download.
    _set_slider(at, "eval_train_fraction", 0.5)
    _set_slider(at, "eval_k", 1)
    _set_number_input(at, "eval_min_product_frequency", 1)
    eval_button = next(b for b in at.button if b.label == "Run evaluation")
    eval_button.click().run()
    assert not at.exception
    assert "Download evaluation details (first 100 cases, CSV)" in {
        d.label for d in at.download_button
    }

    # Recommend -> suggestions download.
    cart_widget = next(
        m for m in at.multiselect if getattr(m, "key", "") == "rec_cart"
    )
    cart_widget.set_value(["A"]).run()
    recommend_button = next(b for b in at.button if b.label == "Recommend")
    recommend_button.click().run()
    assert not at.exception
    assert "Download suggestions (CSV)" in {d.label for d in at.download_button}
