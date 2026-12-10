"""
Verification tests for rule lifecycle labels (P8).

These tests check that :func:`src.time_compare.label_rule_lifecycles` assigns
stable/emerging/fading/seasonal labels correctly against the window presence
matrix, and that the labels stored in the P7 precomputed store agree with a
fresh re-labelling of the same windows.
"""

import math
from pathlib import Path

import pandas as pd
import pytest

from src.time_compare import (
    DEFAULT_STABLE_RATIO,
    LIFECYCLE_LABELS,
    label_rule_lifecycles,
    load_precomputed_store,
    precomputed_store_available,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = REPO_ROOT / "docs" / "time_window_report.md"


def make_rule_windows(patterns):
    """Build a rule_windows frame from a list of boolean presence tuples."""
    if not patterns:
        return pd.DataFrame({"rule_id": pd.Series(dtype="object")})
    n_windows = len(patterns[0])
    data = {"rule_id": [f"R-{i}" for i in range(len(patterns))]}
    for index in range(n_windows):
        data[f"W{index + 1:02d}"] = [bool(row[index]) for row in patterns]
    return pd.DataFrame(data)


def make_windows(n_windows, excluded=()):
    labels = [f"W{index + 1:02d}" for index in range(n_windows)]
    return pd.DataFrame(
        {
            "window": labels,
            "included": [label not in excluded for label in labels],
        }
    )


# --- label ordering ---------------------------------------------------------

def test_lifecycle_labels_order():
    assert LIFECYCLE_LABELS == ("stable", "emerging", "fading", "seasonal")


# --- basic label logic ------------------------------------------------------

def test_stable_requires_first_and_last():
    rule_windows = make_rule_windows(
        [
            (True, True, True, True),    # stable: all four
            (True, True, True, False),   # not stable: missing last -> fading
        ]
    )
    labelled = label_rule_lifecycles(rule_windows)
    assert list(labelled["lifecycle"]) == ["stable", "fading"]


def test_emerging_absent_first_present_last():
    rule_windows = make_rule_windows([(False, True, True, True)])
    labelled = label_rule_lifecycles(rule_windows)
    assert list(labelled["lifecycle"]) == ["emerging"]


def test_fading_present_first_absent_last():
    rule_windows = make_rule_windows([(True, True, True, False)])
    labelled = label_rule_lifecycles(rule_windows)
    assert list(labelled["lifecycle"]) == ["fading"]


def test_middle_only_is_seasonal():
    rule_windows = make_rule_windows([(False, True, False, False)])
    labelled = label_rule_lifecycles(rule_windows)
    assert list(labelled["lifecycle"]) == ["seasonal"]


def test_single_window_is_always_seasonal():
    rule_windows = make_rule_windows([(True,) for _ in range(3)])
    labelled = label_rule_lifecycles(rule_windows)
    assert set(labelled["lifecycle"]) == {"seasonal"}


def test_stable_cutoff_boundary():
    # Four windows -> cutoff = ceil(4 * 0.75) = 3.
    rule_windows = make_rule_windows(
        [
            (True, True, True, False),   # 3 of 4 but no last -> fading
            (True, True, False, True),   # 3 of 4, first+last -> stable
            (True, False, False, True),  # 2 of 4, first+last -> seasonal
        ]
    )
    labelled = label_rule_lifecycles(rule_windows)
    assert list(labelled["lifecycle"]) == ["fading", "stable", "seasonal"]


def test_custom_stable_ratio():
    rule_windows = make_rule_windows([(True, True, False, True)])  # 3 of 4
    strict = label_rule_lifecycles(rule_windows, stable_ratio=1.0)
    assert list(strict["lifecycle"]) == ["seasonal"]
    lenient = label_rule_lifecycles(rule_windows, stable_ratio=0.5)
    assert list(lenient["lifecycle"]) == ["stable"]


# --- excluded windows -------------------------------------------------------

def test_excluded_windows_are_ignored():
    # Rule is absent in W02 but W02 is excluded, so it is present in every
    # included window (W01, W03, W04) and should be stable.
    rule_windows = make_rule_windows([(True, False, True, True)])
    windows = make_windows(4, excluded={"W02"})
    labelled = label_rule_lifecycles(rule_windows, windows)
    assert list(labelled["lifecycle"]) == ["stable"]


# --- validation -------------------------------------------------------------

@pytest.mark.parametrize("ratio", [0, -0.1, 1.5])
def test_invalid_stable_ratio_raises(ratio):
    rule_windows = make_rule_windows([(True, True)])
    with pytest.raises(ValueError, match="stable_ratio"):
        label_rule_lifecycles(rule_windows, stable_ratio=ratio)


def test_input_is_not_mutated():
    rule_windows = make_rule_windows([(True, True, True, True)])
    original = rule_windows.copy(deep=True)
    label_rule_lifecycles(rule_windows)
    pd.testing.assert_frame_equal(rule_windows, original)


# --- P7 store: labels verified against windows ------------------------------

pytestmark_store = pytest.mark.skipif(
    not precomputed_store_available(),
    reason="P7 precomputed store not available",
)


@pytestmark_store
def test_store_lifecycle_matches_window_presence():
    """Re-labelling the stored presence matrix reproduces the stored labels."""
    store = load_precomputed_store()
    matched = store.matched_rules
    presence = matched.drop(columns=["lifecycle"])

    relabelled = label_rule_lifecycles(presence, store.windows)

    assert len(relabelled) == len(matched)
    assert list(relabelled["rule_id"]) == list(matched["rule_id"])
    assert list(relabelled["lifecycle"]) == list(matched["lifecycle"])


@pytestmark_store
def test_store_distribution_matches_metadata():
    store = load_precomputed_store()
    matched = store.matched_rules

    counts = (
        matched["lifecycle"]
        .value_counts()
        .reindex(list(LIFECYCLE_LABELS), fill_value=0)
        .to_dict()
    )

    assert counts == store.metadata["counts"]["lifecycle"]
    assert set(counts) == set(LIFECYCLE_LABELS)
    assert sum(counts.values()) == len(matched)


@pytestmark_store
def test_store_stable_rules_respect_cutoff_and_edges():
    store = load_precomputed_store()
    matched = store.matched_rules
    window_columns = [
        column
        for column in matched.columns
        if column.startswith("W") and column[1:].isdigit()
    ]

    cutoff = math.ceil(len(window_columns) * DEFAULT_STABLE_RATIO)
    stable = matched[matched["lifecycle"] == "stable"]

    assert not stable.empty
    assert stable["W01"].all()
    assert stable["W12"].all()
    assert (stable["appearances"] >= cutoff).all()


# --- report document --------------------------------------------------------

def test_report_documents_distribution():
    """The P8 report exists and records the lifecycle distribution."""
    assert REPORT_PATH.is_file()
    text = REPORT_PATH.read_text(encoding="utf-8")

    assert "`stable`" in text
    assert "`emerging`" in text
    assert "`fading`" in text
    assert "`seasonal`" in text
    # Headline numbers from the store.
    assert "1,286" in text
    assert "2,046" in text
    assert "88.26%" in text
