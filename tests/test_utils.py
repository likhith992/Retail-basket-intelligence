"""
Unit tests for the S7 shared-state helpers in ``src/utils.py``.

These cover the integration contract between the tabs: one fingerprint per
mapped dataset, downstream invalidation when the data changes, preservation
of unrelated session state, and the staleness check the result tabs share.
"""

import pandas as pd
import pytest

from src.utils import (
    DOWNSTREAM_SESSION_KEYS,
    build_pipeline_status,
    clear_downstream_state,
    dataframe_fingerprint,
    params_changed,
    prune_session_cart,
    sync_cleaned_state,
)


def make_mapped_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "InvoiceNo": ["1", "1", "2"],
            "StockCode": ["A", "B", "A"],
            "Quantity": [1, 2, 1],
        }
    )


def make_cleaned(mapped: pd.DataFrame):
    return mapped.copy(), {"before_rows": len(mapped), "after_rows": len(mapped)}


# --- dataframe_fingerprint ---------------------------------------------------

def test_fingerprint_stable_for_equal_frames():
    assert dataframe_fingerprint(make_mapped_df()) == dataframe_fingerprint(
        make_mapped_df()
    )


def test_fingerprint_differs_when_a_cell_changes():
    changed = make_mapped_df()
    changed.loc[0, "Quantity"] = 99
    assert dataframe_fingerprint(make_mapped_df()) != dataframe_fingerprint(changed)


def test_fingerprint_differs_for_different_columns_and_handles_empty():
    renamed = make_mapped_df().rename(columns={"Quantity": "Qty"})
    assert dataframe_fingerprint(make_mapped_df()) != dataframe_fingerprint(renamed)
    empty = make_mapped_df().iloc[0:0]
    assert dataframe_fingerprint(empty) == dataframe_fingerprint(empty.copy())
    assert dataframe_fingerprint(empty) != dataframe_fingerprint(make_mapped_df())
    assert dataframe_fingerprint(None) == "none"


# --- clear_downstream_state --------------------------------------------------

def test_clear_downstream_removes_results_but_keeps_inputs_and_widgets():
    state = {
        "mapped_df": make_mapped_df(),
        "raw_df": make_mapped_df(),
        "thresholds": {"min_support": 0.02},
        "thr_min_support": 0.02,
        "rec_cart": ["A"],
        **{key: object() for key in DOWNSTREAM_SESSION_KEYS},
    }
    cleared = clear_downstream_state(state)
    assert set(cleared) == set(DOWNSTREAM_SESSION_KEYS)
    for key in DOWNSTREAM_SESSION_KEYS:
        assert key not in state
    assert {"mapped_df", "raw_df", "thresholds", "thr_min_support", "rec_cart"} <= set(state)


# --- sync_cleaned_state ------------------------------------------------------

def test_sync_first_call_stores_cleaned_without_clearing():
    mapped = make_mapped_df()
    cleaned, report = make_cleaned(mapped)
    state: dict = {}
    changed = sync_cleaned_state(state, mapped, cleaned, report)
    # No previous fingerprint: nothing downstream existed to invalidate, and
    # the call itself is reported as a change from "no data".
    assert changed is True
    assert state["cleaned_df"] is cleaned
    assert state["data_fingerprint"] == dataframe_fingerprint(mapped)


def test_sync_same_frame_preserves_downstream_results():
    mapped = make_mapped_df()
    cleaned, report = make_cleaned(mapped)
    state: dict = {}
    sync_cleaned_state(state, mapped, cleaned, report)
    state["rules_df"] = pd.DataFrame({"rule_id": ["R-1"]})
    state["eval_result"] = object()

    changed = sync_cleaned_state(state, mapped, cleaned, report)
    assert changed is False
    assert "rules_df" in state
    assert "eval_result" in state


def test_sync_new_data_clears_downstream_results():
    mapped = make_mapped_df()
    cleaned, report = make_cleaned(mapped)
    state: dict = {}
    sync_cleaned_state(state, mapped, cleaned, report)
    state["rules_df"] = pd.DataFrame({"rule_id": ["R-1"]})
    state["tc_labeled_rules"] = pd.DataFrame({"rule_id": ["R-1"]})
    state["thresholds"] = {"min_support": 0.02}

    other = make_mapped_df()
    other.loc[0, "StockCode"] = "Z"
    other_cleaned, other_report = make_cleaned(other)
    changed = sync_cleaned_state(state, other, other_cleaned, other_report)

    assert changed is True
    assert "rules_df" not in state
    assert "tc_labeled_rules" not in state
    assert state["cleaned_df"] is other_cleaned
    assert state["thresholds"] == {"min_support": 0.02}  # widgets preserved
    assert state["data_fingerprint"] == dataframe_fingerprint(other)


def test_sync_equal_content_new_frame_is_not_a_change():
    # Re-applying the same mapping yields an equal (but new) frame: the
    # fingerprint matches, so mined results survive the rerun.
    mapped = make_mapped_df()
    cleaned, report = make_cleaned(mapped)
    state: dict = {}
    sync_cleaned_state(state, mapped, cleaned, report)
    state["rules_df"] = pd.DataFrame({"rule_id": ["R-1"]})

    twin = make_mapped_df()
    twin_cleaned, twin_report = make_cleaned(twin)
    changed = sync_cleaned_state(state, twin, twin_cleaned, twin_report)
    assert changed is False
    assert "rules_df" in state


# --- params_changed ----------------------------------------------------------

def test_params_changed_detects_drift_and_missing_keys():
    stored = {"min_support": 0.02, "k": 5}
    assert params_changed(stored, {"min_support": 0.02, "k": 5}) is False
    assert params_changed(stored, {"min_support": 0.05, "k": 5}) is True
    assert params_changed(stored, {"min_support": 0.02, "new": 1}) is True
    # Extra stored keys do not matter; no stored result is never stale.
    assert params_changed({**stored, "extra": 1}, {"k": 5}) is False
    assert params_changed(None, {"k": 5}) is False


# --- prune_session_cart (S8) -------------------------------------------------

def test_prune_session_cart_removes_unknown_codes_keeps_order():
    state: dict = {"rec_cart": ["B", "X", "A", "gone"]}
    removed = prune_session_cart(state, {"A", "B"})
    assert removed == ["X", "gone"]
    assert state["rec_cart"] == ["B", "A"]


def test_prune_session_cart_noop_cases():
    state: dict = {}
    assert prune_session_cart(state, {"A"}) == []
    assert "rec_cart" not in state

    state = {"rec_cart": ["A", "B"]}
    assert prune_session_cart(state, ["A", "B", "C"]) == []
    assert state["rec_cart"] == ["A", "B"]


# --- build_pipeline_status (S8) ------------------------------------------------

def test_build_pipeline_status_progression():
    assert build_pipeline_status({}, None) == "Source: — · no mapping applied yet"

    mapped_only = {"mapped_df": make_mapped_df()}
    status = build_pipeline_status(mapped_only, "retail.csv")
    assert status == "Source: retail.csv · mapped — not cleaned yet"

    ready = {
        "mapped_df": make_mapped_df(),
        "cleaned_df": make_mapped_df(),
        "rules_df": pd.DataFrame({"rule_id": ["R-1", "R-2"]}),
        "tc_labeled_rules": pd.DataFrame({"rule_id": ["R-1"]}),
        "eval_result": object(),
    }
    status = build_pipeline_status(ready, "retail.csv")
    assert status == (
        "Source: retail.csv · 3 cleaned rows · 2 static rules mined · "
        "time comparison ready · evaluation ready"
    )

    cleaned_no_rules = {"cleaned_df": make_mapped_df()}
    status = build_pipeline_status(cleaned_no_rules, "retail.csv")
    assert "no static rules mined yet" in status
