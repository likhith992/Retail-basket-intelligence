**Last updated:** 2026-12-09

**Current phase:** Week 3 — Time-Aware Comparison

## Phase Progress

| Foundation & Data Contract | Week 1 | ✅ Complete | L1 — UCI download, column inspection, data_loading.py |
| Cleaning & Static Rule Mining | Week 2 | ✅ Complete | L2 — Cleaning pipeline; L3 — StockCode lookup + basket matrix; L4 — Basket matrix included in L3; L5 — End-to-end pipeline; L6 — Smoke tests; K2 — Antecedent matching |
| Time-Aware Comparison | Week 3 | 🟡 In progress | P3 — Equal-length windows (merged, PR #14); P4 — Per-window Apriori + matching (merged, PR #16); P5 — Lifecycle labels (merged, PR #18); P6 — FP-Growth comparison (PR #19 open); S4 — Time Compare tab (merged, PR #20); P7 — Precomputed JSON store + cached app loader (complete locally, uncommitted) |

## Pragathi (P1–P8)

| Code | Status | Notes |
|------|--------|-------|
| P1 | ✅ Complete | Rule schema + mlxtend API contract + mining helpers (`src/mining.py`, `docs/rule_schema.md`) — merged to main (PR #8) |
| P2 | ✅ Complete | Static Apriori in `mine_rules()` + 23 tests (`tests/test_mining.py`) — merged to main (PR #9) |
| P3 | ✅ Complete | Equal-length windows + minimum basket flag in `src/time_compare.py` + 27 tests (`tests/test_time_compare.py`) — merged to main (PR #14) |
| P4 | ✅ Complete | Per-window Apriori + cross-window matching in `src/time_compare.py` + 12 tests — merged to main (PR #16); default window `min_support=0.025` |
| P5 | ✅ Complete | Lifecycle labels (stable/emerging/fading/seasonal) in `src/time_compare.py` + 8 tests — merged to main (PR #18) |
| P6 | ✅ Complete | Optional FP-Growth in `mine_rules(..., algorithm="fpgrowth")`, `mine_rules_fpgrowth()` and `mine_window_rules(..., algorithm="fpgrowth")` + 11 tests + `docs/fp_growth_comparison.md` — PR #19 open, awaiting review |
| P7 | 🟡 Complete locally | `data/precomputed_rules.json` + `build_precomputed_store()` / `load_precomputed_store()` + app cached loader + `docs/precomputed_store.md`; 9 P7 tests; 2,046 rule-window rows / 1,286 unique rules; uncommitted |

## Corpus

| Code | Status | Notes |
|------|--------|-------|
| K1 | ✅ Complete | K-means clustering + "clustering quality" chart (`src/clustering.py`) — merged to main (PR #10) |
| K2 | ✅ Complete | Antecedent matching for lifecycle labeling — merged to main (PR #13) |
| S1 | ✅ Complete | Streamlit app scaffold + data uploader + column mapping UI — merged to main (PR #15) |
| S2 | ✅ Complete | Explore tab: cleaned aggregates, per-product metrics, chart builders — merged to main (PR #17) |
| S3 | ✅ Complete | Rules tab: `mine_rules_for_ui()` + display + `format_rules_for_display` — merged to main (PR #19) |
| S4 | ✅ Complete | Time Compare tab: window mining, lifecycle labels, per-window Apriori — merged to main (PR #20) |
| S5 | ✅ Complete | Recommend tab: cart suggestions with explanations & popularity fallback — merged to main (PR #25) |

## Release

| Milestone | Status |
|-----------|--------|
| All P1–P7 implemented and tested locally | 🟡 In progress |
| P6 (FP-Growth comparison) PR #19 merged | ✅ Done |
| P7 (precomputed store + app loader) ready for separate PR | 🟡 Pending |
| Full test suite (271 passed, 1 skipped) | ✅ Green |