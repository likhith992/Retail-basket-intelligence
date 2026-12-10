"""
Shared integration utilities for the Streamlit dashboard (S7).

These small pure helpers connect the five tabs to one shared data state:

* :func:`dataframe_fingerprint` — identity of the mapped dataset, so a new
  upload/mapping can be told apart from the previous one.
* :func:`sync_cleaned_state` — store freshly cleaned data in session state
  and clear every downstream result (mined rules, time comparison,
  recommendations, evaluation) whenever the underlying data changed.
  Without this, changing the file would leave tabs showing results mined
  from the *previous* file.
* :func:`params_changed` — staleness check shared by the result tabs: a
  stored result is stale when any parameter it was computed with differs
  from the current controls.

Owned by: S B Adhya (4JK24CS103) — Interface & Documentation.
"""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, MutableMapping, Optional

import pandas as pd

#: Session-state keys holding the cleaned copy of the mapped data.
CLEANED_SESSION_KEYS: tuple[str, ...] = ("cleaned_df", "cleaning_report")

#: Session-state keys holding per-tab heavy results. Every one of these is
#: derived from the cleaned data, so all of them must be dropped when the
#: underlying data changes (S7 integration rule).
DOWNSTREAM_SESSION_KEYS: tuple[str, ...] = CLEANED_SESSION_KEYS + (
    "rules_df",
    "rules_info",
    "tc_windows",
    "tc_labeled_rules",
    "tc_info",
    "rec_result",
    "rec_params",
    "eval_result",
    "eval_info",
)

#: Session-state keys recording which mapped dataset the state belongs to.
FINGERPRINT_SESSION_KEYS: tuple[str, ...] = (
    "data_fingerprint",
    "_data_source_id",
    "_data_signature",
)


def dataframe_fingerprint(df: Optional[pd.DataFrame]) -> str:
    """
    Stable content fingerprint of a DataFrame (shape + columns + cell hash).

    Two frames with identical columns and values fingerprint equally,
    regardless of object identity; any cell difference changes the digest.
    ``None`` fingerprints as ``"none"`` and an empty frame hashes only its
    shape/columns.
    """
    if df is None:
        return "none"
    digest = hashlib.sha256()
    digest.update(str(df.shape).encode())
    digest.update("\x1f".join(str(col) for col in df.columns).encode())
    if not df.empty:
        hashed = pd.util.hash_pandas_object(df, index=True)
        digest.update(hashed.values.tobytes())
    return digest.hexdigest()


def clear_downstream_state(state: MutableMapping[str, Any]) -> list[str]:
    """
    Drop all cleaned/downstream results from ``state``; return cleared keys.

    Widget/threshold keys (``thr_*``, ``rec_cart``, …) and the raw/mapped
    inputs are deliberately preserved — only results derived from the
    cleaned data are invalidated.
    """
    cleared = [key for key in DOWNSTREAM_SESSION_KEYS if key in state]
    for key in cleared:
        state.pop(key, None)
    return cleared


def params_changed(
    stored: Optional[Mapping[str, Any]], current: Mapping[str, Any]
) -> bool:
    """
    True when a stored result is stale w.r.t. the current controls.

    ``stored`` is the info/params dict saved when the result was computed;
    any key in ``current`` whose stored value differs (or is missing) marks
    the result stale. No stored result (``None``) is never stale — callers
    only invoke this once a result exists.
    """
    if stored is None:
        return False
    return any(stored.get(key) != value for key, value in current.items())


def prune_session_cart(state: MutableMapping[str, Any], valid_codes: Any) -> list[str]:
    """
    Drop cart selections (``rec_cart``) that no longer exist in the data (S8).

    Widget state survives a data change by design, but a multiselect value
    naming products from the previous file is meaningless (and can error)
    in the new file. Returns the removed codes, preserving the order of
    the survivors. No ``rec_cart`` key is a no-op.
    """
    cart = state.get("rec_cart")
    if not cart:
        return []
    valid = {str(code) for code in valid_codes}
    kept = [str(code) for code in cart if str(code) in valid]
    removed = [str(code) for code in cart if str(code) not in valid]
    if removed:
        state["rec_cart"] = kept
    return removed


def build_pipeline_status(state: Mapping[str, Any], source_name: Any = None) -> str:
    """
    One-line pipeline readiness summary for the dashboard header (S8).

    Derived purely from session state: source, cleaned rows, and which
    downstream results are ready. Returned as a single ``" · "``-joined
    string so the UI can render it as one caption.
    """
    parts = [f"Source: {source_name or '—'}"]
    cleaned = state.get("cleaned_df")
    if cleaned is not None:
        parts.append(f"{len(cleaned):,} cleaned rows")
    elif state.get("mapped_df") is not None:
        parts.append("mapped — not cleaned yet")
    else:
        parts.append("no mapping applied yet")

    rules = state.get("rules_df")
    if rules is not None:
        parts.append(f"{len(rules):,} static rules mined")
    elif cleaned is not None:
        parts.append("no static rules mined yet")

    if state.get("tc_labeled_rules") is not None:
        parts.append("time comparison ready")
    if state.get("eval_result") is not None:
        parts.append("evaluation ready")
    return " · ".join(parts)


def sync_cleaned_state(
    state: MutableMapping[str, Any],
    mapped_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    cleaning_report: Mapping[str, Any],
) -> bool:
    """
    Store cleaned data in session ``state``, invalidating downstream results
    when the mapped data changed since the previous sync.

    Returns True when the fingerprint changed (downstream results were
    cleared). Re-syncing the same mapped frame keeps existing results, so
    ordinary widget interactions (sliders, tab buttons) never discard work.
    The fingerprint is recomputed only for a new mapped-frame object;
    session state keeps the same object across reruns.
    """
    signature = (mapped_df.shape, tuple(str(col) for col in mapped_df.columns))
    if (
        state.get("_data_source_id") == id(mapped_df)
        and state.get("_data_signature") == signature
        and state.get("data_fingerprint")
    ):
        fingerprint = state["data_fingerprint"]
        changed = False
    else:
        fingerprint = dataframe_fingerprint(mapped_df)
        changed = state.get("data_fingerprint") != fingerprint
        state["_data_source_id"] = id(mapped_df)
        state["_data_signature"] = signature
        state["data_fingerprint"] = fingerprint

    if changed:
        clear_downstream_state(state)

    state["cleaned_df"] = cleaned_df
    state["cleaning_report"] = dict(cleaning_report)
    return changed
