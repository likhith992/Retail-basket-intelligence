# State: Retail Basket Intelligence

**Last updated:** 2026-12-09  
**Current phase:** Week 3 — Time-Aware Comparison  
**Overall status:** 🟢 In progress — L1–L6, P1–P6, K1–K3, S1–S4 complete and merged; L7 code merged via PR #21; K4 popularity fallback in PR #24, awaiting review

## Phase Progress

| Phase | Weeks | Status | Completed Tasks |
|-------|-------|--------|-----------------|
| Foundation & Data Contract | Week 1 | ✅ Complete | L1 — UCI download, column inspection, data_loading.py |
| Cleaning & Static Rule Mining | Week 2 | ✅ Complete | L2 — Cleaning pipeline; L3 — StockCode lookup + basket matrix; L4 — Basket matrix included in L3; L5 — End-to-end pipeline; L6 — Smoke tests; K2 — Antecedent matching |
| Time-Aware Comparison | Week 3 | 🟡 In progress | P3 — Equal-length windows (merged, PR #14); P4 — Per-window Apriori + matching (merged, PR #16); P5 — Lifecycle labels (merged, PR #18); P6 — FP-Growth comparison (merged, PR #19); S4 — Time Compare tab (merged, PR #20) |
| Recommender & Evaluation | Week 4 | 🟡 In progress | K1–K3 merged (contract, matching, ranking/explanations); K4 popularity fallback in PR; K5–K8 pending |
| Integration & Performance | Week 5 | ⬜ Not started | — |
| Testing, Report, Demo | Week 6 | ⬜ Not started | — |

## Task Completion (by member)

### Likhith (L1–L8)
| Code | Status | Notes |
|------|--------|-------|
| L1 | ✅ Complete | UCI dataset downloaded, inspected, data_loading.py created — merged to main |
| L2 | ✅ Complete | Cleaning pipeline — cleaning.py + test_cleaning.py — merged to main |
| L3 | ✅ Complete | StockCode lookup + basket matrix — basket_matrix.py + test_basket_matrix.py — merged to main |
| L4 | ✅ Complete | Boolean basket matrix — included in L3 (build_basket_matrix in basket_matrix.py) |
| L5 | ✅ Complete | End-to-end pipeline in `src/pipeline_integration.py` + `tests/test_pipeline.py` — merged to main (PR #11) |
| L6 | ✅ Complete | Smoke tests + before/after row counts in `tests/test_pipeline.py` — merged to main (PR #12) |
| L7 | ⬜ Ready | Depends on L6 + P2 — both merged, can start |
| L8 | ⬜ Pending | Depends on L7 |

### Pragathi (P1–P8)
| Code | Status | Notes |
|------|--------|-------|
| P1 | ✅ Complete | Rule schema + mlxtend API contract + mining helpers (`src/mining.py`, `docs/rule_schema.md`) — merged to main (PR #8) |
| P2 | ✅ Complete | Static Apriori in `mine_rules()` + 23 tests (`tests/test_mining.py`) — merged to main (PR #9) |
| P3 | ✅ Complete | Equal-length windows + minimum basket flag in `src/time_compare.py` + 27 tests (`tests/test_time_compare.py`) — merged to main (PR #14) |
| P4 | ✅ Complete | Per-window Apriori + cross-window matching in `src/time_compare.py` + 12 tests — merged to main (PR #16); default window `min_support=0.025` |
| P5 | ✅ Complete | Lifecycle labels (stable/emerging/fading/seasonal) in `src/time_compare.py` + 8 tests — merged to main (PR #18) |
| P6 | ✅ Complete | Optional FP-Growth in `mine_rules(..., algorithm="fpgrowth")`, `mine_rules_fpgrowth()` and `mine_window_rules(..., algorithm="fpgrowth")` + 11 tests + `docs/fp_growth_comparison.md` — merged via PR #19 |
| P7 | ⬜ Ready | Depends on P6 (complete locally) |
| P8 | ⬜ Pending | |

### Khushi (K1–K8)
| Code | Status | Notes |
|------|--------|-------|
| K1 | ✅ Complete | Recommender contract (`src/recommender.py`, `docs/recommender_contract.md`) — merged to main (PR #6) |
| K2 | ✅ Complete | Antecedent matching + cart exclusion in `match_rules()` + tests (`tests/test_recommender.py`) — merged to main (PR #10) |
| K3 | ✅ Complete | Ranking, duplicate resolution, top-K and explanation sentences in `rank_candidates()` + `recommend()` rule-match path + 43 tests — merged via PR #23 |
| K4 | ✅ Complete | Popularity fallback in `recommend()` (cart exclusion, popularity-desc/product-asc order, top-K, neutral non-rule fields) + 14 tests — `feat/khushi` (PR #24 open, awaiting review) |
| K5 | ⬜ Pending | Depends on P7 |
| K6 | ⬜ Pending | Depends on K5 |
| K7 | ⬜ Pending | Depends on K6 |
| K8 | ⬜ Pending | Depends on K4 |

### S B Adhya (S1–S10)
| Code | Status | Notes |
|------|--------|-------|
| S1 | ✅ Complete | Streamlit scaffold, uploader, column-mapping UI, sidebar thresholds — `src/app.py`, `streamlit_app.py`, `tests/test_app.py` (19 tests) |
| S2 | ✅ Complete | Explore tab: KPIs, top products, basket size distribution, daily sales (Plotly) from cleaned data — `src/app.py`, `tests/test_app.py` (11 new tests) |
| S3 | ✅ Complete | Rules tab: on-demand Apriori mining (sidebar thresholds) + rule table with support/confidence/lift, CSV download — `src/app.py`, `tests/test_app.py` (7 new tests). Reproduces P2's 62 rules on bundled UCI at defaults |
| S4 | ✅ Complete | Time Compare tab: windows table, lifecycle metrics/chart, labeled-rules table with filter — built on merged P3–P5 (`src/time_compare.py`) without P6 by team decision (P6 FP-Growth comparison is not an input to this tab; still pending with Pragathi). Reproduces P5 counts on bundled UCI at defaults |
| S5 | ⬜ Pending | Depends on K4 |
| S6 | ⬜ Pending | Depends on K7 |
| S7 | ⬜ Pending | Depends on L8, P8, K7 |
| S8 | ⬜ Pending | |
| S9 | ⬜ Pending | Depends on all complete |
| S10 | ⬜ Pending | |

## Active PRs

- PR #24: K4 — Popularity-based cold-start fallback (`feat/khushi` → `main`) — open, awaiting review

## Merged PRs

- PR #1: L1 — UCI dataset + data_loading module
- PR #2: L2 — Cleaning pipeline
- PR #3: L3 — StockCode lookup + basket matrix
- PR #4: STATE.md — L1–L4 marked complete
- PR #6: K1 — Recommender contract
- PR #7: PR-PLAN.md — L1–L4 marked complete
- PR #8: P1 — Rule schema + mlxtend API contract
- PR #9: P2 — Static Apriori mining
- PR #10: K2 — Antecedent matching and cart exclusion
- PR #11: L5 — End-to-end pipeline integration
- PR #12: L6 — Smoke test data flow + before/after row counts
- PR #13: S1 — Streamlit scaffold, uploader, column mapping, sidebar thresholds
- PR #14: P3 — Equal-length time windows + minimum basket flag
- PR #15: S2 — Explore tab (KPIs, top products, basket size, sales over time)
- PR #16: P4 — Per-window Apriori + cross-window rule matching
- PR #17: S3 — Rules tab (on-demand Apriori mining + rule table)
- PR #18: P5 — Rule lifecycle labels (stable/emerging/fading/seasonal)
- PR #20: S4 — Time Compare tab
- PR #21: L7 — pipeline integration smoke tests

## Honesty Rule Compliance

- P2 measured on full UCI: 62 rules at `min_support=0.02`, `max_len=3`, 0.8 s
  (19,944 invoices × 3,476 products) — recorded, not yet reported as a result
- P3 measured on full UCI: 12 equal windows, 1,122–3,017 baskets each, all
  included at `min_baskets=50`; all 524,878 rows assigned. With
  `min_baskets=1800`, 9 windows are flagged undersized
- P4 measured on full UCI with the 0.025 window default: 2,046 rule-window
  rows, 1,286 unique rules, 3 rules present in all 12 windows; mining 1.5 s,
  matching 0.03 s. The static 0.02 threshold produced ~158,600 unique rules,
  so the window default is deliberately higher
- P5 measured on full UCI (included windows only): 1,286 rules labelled
  5 stable, 89 emerging, 57 fading and 1,135 seasonal; full mining + matching
  + labelling 5.0 s. Definitions: stable = >=75% of included windows and both
  endpoints; emerging = absent first, present last; fading = present first,
  absent last; seasonal = remaining patterns
- S4 measured on full UCI via the UI pipeline at defaults (12 windows,
  `min_baskets=50`, window support 0.025, confidence 0.5, lift 1.0,
  `max_len=3`, frequency ≥ 5): 2,046 rule-window rows → 1,286 unique rules
  labelled 5 stable, 89 emerging, 57 fading, 1,135 seasonal — exactly
  reproducing the P4/P5 measurements above
- P6 measured on full UCI (5 timed rounds, matrix construction excluded):
  static 62 rules — Apriori median 0.805 s, FP-Growth median 1.783 s (2.22×
  slower); 12 windows 2,046 rows / 1,286 unique rules — Apriori 0.837 s,
  FP-Growth 2.205 s (2.63× slower). Both algorithms produced exactly identical
  rule DataFrames; Apriori remains the default. Full setup in
  `docs/fp_growth_comparison.md`
- Task codes reflect actual state: L1–L6, P1–P6, K1–K3 and S1–S4
  complete/merged; L7 code merged; K4 in PR #24; P7–P8, K5–K8,
  S5–S10 pending
- No illustrative results presented as real

---

*Update this file at every phase transition and after each PR merge.*