# State: Retail Basket Intelligence

**Last updated:** 2026-12-10  
**Current phase:** Week 5 — Integration & Performance
**Overall status:** 🟢 In progress — L1–L8, P1–P8, K1–K8, S1–S9 complete/merged (through PR #39); S10 implemented on `feat/sba` (PR pending) — final task

## Phase Progress

| Phase | Weeks | Status | Completed Tasks |
|-------|-------|--------|-----------------|
| Foundation & Data Contract | Week 1 | ✅ Complete | L1 — UCI download, column inspection, data_loading.py |
| Cleaning & Static Rule Mining | Week 2 | ✅ Complete | L2 — Cleaning pipeline; L3 — StockCode lookup + basket matrix; L4 — Basket matrix included in L3; L5 — End-to-end pipeline; L6 — Smoke tests; K2 — Antecedent matching |
| Time-Aware Comparison | Week 3 | ✅ Complete | P3 — Equal-length windows (merged, PR #14); P4 — Per-window Apriori + matching (merged, PR #16); P5 — Lifecycle labels (merged, PR #18); P6 — FP-Growth comparison (merged, PR #19); S4 — Time Compare tab (merged, PR #20); P7 — Precomputed JSON store + cached app loader (merged, PR #31) |
| Recommender & Evaluation | Week 4 | ✅ Complete | K1–K8 merged (contract, matching, ranking/explanations, fallback, time-split holdout, hit-rate @ K, baseline comparison PR #32, fixture tests PR #34); S5 merged via PR #25; S6 Evaluation tab merged via PR #35 |
| Integration & Performance | Week 5 | 🟡 In progress | S7 merged via PR #37; S8 dashboard polish + session-state hardening on `feat/sba` (PR pending) |
| Testing, Report, Demo | Week 6 | ✅ Complete (PR pending) | S9 merged via PR #39; S10 honesty audit applied to report/slides/demo script on `feat/sba` (PR pending) |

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
| L7 | ✅ Complete | End-to-end pipeline integration smoke tests in `tests/test_pipeline.py` — merged to main (PRs #21/#22) |
| L8 | ✅ Complete | Data quality report tests in `tests/test_pipeline.py` — merged to main (PR #33) |

### Pragathi (P1–P8)
| Code | Status | Notes |
|------|--------|-------|
| P1 | ✅ Complete | Rule schema + mlxtend API contract + mining helpers (`src/mining.py`, `docs/rule_schema.md`) — merged to main (PR #8) |
| P2 | ✅ Complete | Static Apriori in `mine_rules()` + 23 tests (`tests/test_mining.py`) — merged to main (PR #9) |
| P3 | ✅ Complete | Equal-length windows + minimum basket flag in `src/time_compare.py` + 27 tests (`tests/test_time_compare.py`) — merged to main (PR #14) |
| P4 | ✅ Complete | Per-window Apriori + cross-window matching in `src/time_compare.py` + 12 tests — merged to main (PR #16); default window `min_support=0.025` |
| P5 | ✅ Complete | Lifecycle labels (stable/emerging/fading/seasonal) in `src/time_compare.py` + 8 tests — merged to main (PR #18) |
| P6 | ✅ Complete | Optional FP-Growth in `mine_rules(..., algorithm="fpgrowth")`, `mine_rules_fpgrowth()` and `mine_window_rules(..., algorithm="fpgrowth")` + 11 tests + `docs/fp_growth_comparison.md` — merged via PR #19 |
| P7 | ✅ Complete — merged via PR #31 | `data/precomputed_rules.json` + `build_precomputed_store()` / `load_precomputed_store()` + app cached loader + `docs/precomputed_store.md`; 9 P7 tests; 2,046 rule-window rows / 1,286 unique rules; merged via PR #31 |
| P8 | ✅ Complete | Time-window comparison report `docs/time_window_report.md` + `tests/test_rule_labels.py` (17 tests); distribution stable 5 / emerging 89 / fading 57 / seasonal 1,135 over 12 windows; labels verified against window presence |

### Khushi (K1–K8)
| Code | Status | Notes |
|------|--------|-------|
| K1 | ✅ Complete | Recommender contract (`src/recommender.py`, `docs/recommender_contract.md`) — merged to main (PR #6) |
| K2 | ✅ Complete | Antecedent matching + cart exclusion in `match_rules()` + tests (`tests/test_recommender.py`) — merged to main (PR #10) |
| K3 | ✅ Complete | Ranking, duplicate resolution, top-K and explanation sentences in `rank_candidates()` + `recommend()` rule-match path + 43 tests — merged via PR #23 |
| K4 | ✅ Complete | Popularity fallback in `recommend()` (cart exclusion, popularity-desc/product-asc order, top-K, neutral non-rule fields) + 14 tests — merged to main (PR #24) |
| K5 | ✅ Complete | Time-split holdout: chronological train/test split with no leakage + train-only rule mining in `src/evaluation.py` + 30 tests — merged via PR #27; uses P2/P3 infrastructure on main (P7 precomputed store not required for core split) |
| K6 | ✅ Complete | Hit rate @ K: leave-one-out per eligible test basket (≥2 products), recommend top-K from train rules + train popularity fallback, `hit_rate_at_k = hits / cases` — merged via PR #30 |
| K7 | ✅ Complete | Most-popular baseline comparison: rule-based vs baseline hit rate @ K in `evaluate()` — `src/evaluation.py` + 11 tests — merged to main (PR #32) |
| K8 | ✅ Complete | Rule-fixture unit tests for end-to-end recommender logic — `tests/test_recommender.py` + 7 tests — merged to main (PR #34) |

### S B Adhya (S1–S10)
| Code | Status | Notes |
|------|--------|-------|
| S1 | ✅ Complete | Streamlit scaffold, uploader, column-mapping UI, sidebar thresholds — `src/app.py`, `streamlit_app.py`, `tests/test_app.py` (19 tests) |
| S2 | ✅ Complete | Explore tab: KPIs, top products, basket size distribution, daily sales (Plotly) from cleaned data — `src/app.py`, `tests/test_app.py` (11 new tests) |
| S3 | ✅ Complete | Rules tab: on-demand Apriori mining (sidebar thresholds) + rule table with support/confidence/lift, CSV download — `src/app.py`, `tests/test_app.py` (7 new tests). Reproduces P2's 62 rules on bundled UCI at defaults |
| S4 | ✅ Complete | Time Compare tab: windows table, lifecycle metrics/chart, labeled-rules table with filter — built on merged P3–P5 (`src/time_compare.py`) without P6 by team decision (P6 FP-Growth comparison is not an input to this tab; still pending with Pragathi). Reproduces P5 counts on bundled UCI at defaults |
| S5 | ✅ Complete | Recommend tab: cart multiselect + top-K, ranked suggestions with contract explanations (rule path) and popularity fallback — `src/app.py`, `tests/test_app.py` (6 new tests) |
| S6 | ✅ Complete | Evaluation tab: time-split hit-rate @ K chart vs most-popular baseline (Khushi's `build_holdout`/`evaluate`), params + periods + runtime caption — `src/app.py`, `tests/test_app.py` (5 new tests). Measured on bundled UCI at defaults: 3.1% vs 1.7% baseline (see Honesty section) |
| S7 | ✅ Complete — merged via PR #37 | All tabs connected on one shared cleaned dataset (`main()` sync via `src/utils.py` fingerprint; new data invalidates downstream rules/time/recommend/eval results); caching on label map, popularity, Explore aggregates, `evaluate()` plus existing load/clean/basket/mine/windows/holdout caches; sidebar **Mine** lazy trigger (+ per-tab run buttons) — nothing mines on load/mapping; Time Compare wired to P7 precomputed store with provenance (`tc_use_precomputed`); S7 AppTests in `tests/test_app.py` + `tests/test_utils.py`. Verified on bundled UCI: 524,878 cleaned rows, sidebar Mine reproduces P2's 62 rules, reruns preserve results |
| S8 | ✅ Complete — merged via PR #38 | Dashboard polish: consistent `plotly_white` chart theme; pipeline-status footer + sidebar About/how-to-use panel; sidebar Mine section renders after the cleaning sync with status captions below its handler (no one-run-stale state); cart selections pruned to the current dataset on data change (`prune_session_cart`); cleaning/mining/recommend failures surfaced in-UI instead of crashing; CSV downloads added to Time Compare, Recommend and Evaluation tabs (Rules already had one). S8 AppTests + utils tests in `tests/test_app.py`/`tests/test_utils.py`; re-verified on bundled UCI after the polish (524,878 cleaned rows, sidebar Mine = 62 rules, reruns preserve results) |
| S9 | ✅ Complete — merged via PR #39 | Written report `docs/report.md` (all measured UCI numbers, traceability, limitations); 12-slide deck `docs/slides.pptx` generated reproducibly by `docs/build_slides.py` (python-pptx added to requirements) with speaker notes/demo timings; live demo rehearsed end-to-end via AppTest on bundled UCI plus synthetic fallback `docs/demo_sample.csv` and script `docs/demo_rehearsal.md`. Honesty rule applied throughout (recorded vs live vs synthetic clearly labelled); formal S10 pass remains next |
| S10 | ✅ Complete — `feat/sba` (PR pending) | Honesty audit of report + slides + demo script: corrected stable-vs-every-window conflation (5 labelled stable ≥9/12; only 3 in all 12), “~158,600 unique rules” (not rule rows), qualified “any retailer's file” claims to verified UCI + synthetic alias fixtures; explicit NOT-built/future-scope labelling (personalisation, forecasting, real-time mining, significance screening); evidence register added (report Appendix D + demo-script honesty register) classifying every number as live/recorded/snapshot/synthetic. Slides regenerated; grep-verified no unproduced claims remain |

## Active PRs

- None open (PR #31 P7, PR #33 L8, PR #35 S6, PR #36 P8 all merged)
- S10 on `feat/sba` — PR pending creation/review (S7 #37, S8 #38, S9 #39 merged)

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
- PR #19: P6 — Optional FP-Growth comparison + runtime documentation
- PR #20: S4 — Time Compare tab
- PR #21: L7 — pipeline integration smoke tests
- PR #22: L7 — end-to-end pipeline integration smoke tests (completion)
- PR #23: K3 — Rank candidates and generate explanation sentences
- PR #24: K4 — Popularity-based cold-start fallback
- PR #25: S5 — Recommend tab
- PR #27: K5 — Time-split holdout for hit-rate evaluation
- PR #28: Feat/likhith
- PR #30: K6 — Hit rate @ K evaluation
- PR #31: P7 — Precomputed JSON store + cached app loader
- PR #32: K7 — Most-popular baseline comparison
- PR #33: L8 — Data quality report documentation
- PR #34: K8 — Unit-test recommender logic with rule fixtures
- PR #35: S6 — Evaluation tab UI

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
- S5 verified on full UCI via the UI pipeline: cart `[22698]` with the
  62 S3 rules returns 22697/22699 with lift 18.39 explanations; a
  non-antecedent cart (`POST`) exercises the popularity fallback
- S6 measured on full UCI via the UI pipeline at defaults (train
  fraction 0.7 chronological split, K=5, sidebar thresholds, frequency
  ≥ 5, Apriori): 75 train rules; 7,368 eligible test baskets / 224,057
  leave-one-out cases; hit rate @ 5 = 3.1% (6,953 hits) vs most-popular
  baseline 1.7% (3,834 hits); evaluation runtime 609 s — disclosed in
  the tab and the S6 PR because full-UCI runs are slow
- S7 verified on bundled UCI via AppTest: load → map → clean
  (541,909 → 524,878 rows) with no mining until sidebar **Mine**, which
  reproduced the known 62 static rules at defaults; a subsequent rerun
  preserved the mined rules; selecting a new file before applying its
  mapping clears the previous file's cleaned/results state (covered by
  the S7 AppTests on small fixtures). No new performance numbers claimed
  beyond these measured runs
- S8 verified via AppTests (status strip/About present and same-run fresh,
  rules+cart+recommendation preserved across a slider rerun, cart pruned
  on dataset change, non-numeric Quantity surfaces a cleaning error with
  no crash and keeps the mapping for a fix, downloads present on all
  result tabs) and a bundled-UCI AppTest rerun (same 524,878 cleaned rows
  and 62 rules as S7 — polish changed no computed results)
- S9 rehearsed 2026-12-10: automated AppTest ran the full demo script on
  bundled UCI (524,878 cleaned rows, no mining until Mine, 62 rules,
  precomputed Time Compare 1,286 labelled, cart 22698 → 22697/22699
  lift 18.39, cart POST → popularity fallback, status footer correct);
  synthetic `docs/demo_sample.csv` fallback also verified (rules A↔B/C→A,
  cart A→B, eval hit @ 1 75% vs 75% baseline on the toy fixture)
- S10 audit corrections verified against sources (P7 store stable appearances [12,12,12,9,9]; P4 ~158,600 unique rules; recorded S6 evaluation; P6 FP-Growth timings): report, regenerated slides and demo script now state only sourced claims, with not-built scope explicitly marked and an evidence register (Appendix D). App/utils tests still pass (80)
- Task codes reflect actual state: L1–L8, P1–P8, K1–K8 and S1–S9 complete/merged; S10 complete on `feat/sba` (PR pending) — all tasks complete once merged
- No illustrative results presented as real

---

*Update this file at every phase transition and after each PR merge.*