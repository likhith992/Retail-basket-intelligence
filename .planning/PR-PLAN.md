# Retail Basket Intelligence — PR Plan Per Person

Git workflow and branch strategy for the Retail Basket Intelligence 6-week mini project. **Six capabilities ship in v1**: DATA-01, DATA-02, MINING-01, MINING-02, REC-01, EVAL-01. Each person has one feature branch and multiple work packages (PRs). Packages may merge separately or as one PR once the set is complete and verified. A defect found after merge is fixed in a small follow-up PR on the same branch. Unresolved items are marked pending; nothing is assumed decided.

## Team and Branch Ownership

| Person | USN | Role | Branch | Current responsibility |
|--------|-----|------|--------|------------------------|
| Likhith M Shetty | 4JK24CS063 | Data Preparation & Pipeline Foundation | `feat/likhith` | L1–L8 (repo setup, UCI data, cleaning, basket matrix, pipeline integration, data quality report) |
| Pragathi M Prabhu | 4JK24CS082 | Association Rule Mining & Time Analysis | `feat/pragathi` | P1–P8 (mlxtend API study, static Apriori, time windows, rule labels, FP-Growth opt, precomputed cache, time-window report) |
| Khushi K Kantaria | 4JK24CS056 | Cart Recommender & Hit-Rate Evaluation | `feat/khushi` | K1–K8 (recommender contract, antecedent matching, ranked suggestions, fallback, time-split holdout, hit-rate @ K, baseline comparison, unit tests) |
| S B Adhya | 4JK24CS103 | Streamlit Interface & Documentation | `feat/sba` | S1–S10 (UI scaffolding, all 5 tabs, integration, caching, report, slides, demo, honesty rule) |

**Rule:** Each person maintains their own feature branch and completes their assigned task codes on that branch. Work packages may be opened as separate PRs targeting `main`, or as one PR once the set is complete and verified. A defect discovered after a package merges is fixed in a small follow-up PR on the same branch — it does not reopen the merged package.

---

## PR Rules (Approval and Merging)

1. **No direct pushes or unapproved merges into `main`.**
2. **All four members review PRs that touch their dependency chain.** Final integration approval rests with S B Adhya (interface owner) for full-dashboard PRs.
3. The branch owner must review and address all feedback before approval.
4. Only after required approvals can the branch owner merge their own PR into `main`. No one merges everyone else's PRs — the respective branch owner performs the merge after approval.
5. Each person must sync their feature branch with the latest `main` and run relevant tests before merging.
6. Each PR must include task codes completed (e.g., L4, P2, K3, S5).
7. PRs are not mergeable until task codes are documented and acceptance criteria are verified.
8. **Do not mark a task complete because a plan was written.** Completion requires implementation, tests, and the acceptance criteria below.

---

## Likhith M Shetty (4JK24CS063) — `feat/likhith`

| PR | Content | Files | Acceptance | Depends on | Status |
|----|---------|-------|------------|------------|--------|
| L1 | Initialize GitHub repo; create `requirements.txt`; download UCI Online Retail; inspect columns, data types, missing values | `.gitignore`, `requirements.txt`, `data/online_retail.csv`, `src/data_loading.py` | Repo exists; dependencies install; UCI dataset loaded and inspected; column schema defined | — | ✅ Complete — PR #1 merged |
| L2 | Build cleaning pipeline: drop missing keys, cancelled invoices (InvoiceNo starts with "C"), non-positive qty/price, duplicates | `src/cleaning.py`, `tests/test_cleaning.py` | Cleaning removes invalid rows; before/after row counts documented; unit tests pass | L1 | ✅ Complete — PR #2 merged |
| L3 | Build StockCode → Description lookup table with conflict logging | `src/cleaning.py`, `src/basket_matrix.py` | StockCode used as product key; conflicts logged for same StockCode with multiple descriptions | L2 | ✅ Complete — PR #3 merged |
| L4 | Build Boolean invoice × product basket matrix with aggressive rare-product filtering | `src/basket_matrix.py` | One row per invoice, one Boolean column per product; rare products filtered; memory-aware for 8 GB RAM | L3 | ✅ Complete — Included in PR #3 |
| L5 | Integrate end-to-end pipeline: cleaning → basket matrix → static mining → rules | `src/data_loading.py`, `src/cleaning.py`, `src/basket_matrix.py`, `src/mining.py` | Full pipeline runs from upload to static Apriori rules without crashing | L4 + P2 | ✅ Complete — PR #11 merged |
| L6 | Smoke-test data flow; capture before/after row counts for cleaning | `tests/test_cleaning.py`, `data/cleaned_sample.csv` | Data flow verified end-to-end; cleaning stats visible | L5 | ✅ Complete — PR #12 merged |
| L7 | Integration verification: cleaning → basket matrix → static mining → rules end-to-end smoke test | `tests/test_pipeline.py`, `src/pipeline_integration.py` | End-to-end pipeline smoke test passes; output rules match static Apriori results | L6 + P2 | ✅ Complete — PR #22 merged |
| L8 | Final data quality report: before/after row counts, removed row reasons, StockCode conflict summary | `tests/test_pipeline.py`, `docs/data_quality_report.md` | Data quality report documented; all cleaning steps justified; tests pass | L7 | ✅ Complete — PR #33 |

**Cross-cutting responsibilities (Likhith):**
- Owns data ingestion, cleaning, and basket matrix construction
- Defines column-mapping schema that all other members depend on
- Coordinates data format changes with Pragathi (mining input) and S B Adhya (UI input)

---

## Pragathi M Prabhu (4JK24CS082) — `feat/pragathi`

| PR | Content | Files | Acceptance | Depends on | Status |
|----|---------|-------|------------|------------|--------|
| P1 | Study mlxtend APIs (`apriori`, `fpgrowth`, `association_rules`); design rule output schema | `src/mining.py`, `docs/rule_schema.md` | Rule schema documented; mlxtend APIs understood; output contract defined | — | ✅ Complete — PR #8 merged |
| P2 | Implement static Apriori on cleaned UCI data; compute support/confidence/lift per rule | `src/mining.py`, `tests/test_mining.py` | Static Apriori runs on cleaned basket matrix; rule metrics computed; Tea→Biscuits fixture passes | L4 | ✅ Complete — PR #9 merged |
| P3 | Split UCI date range into equal-length windows; enforce minimum basket count per window | `src/time_compare.py`, `tests/test_time_compare.py` | Date windows created; undersized windows flagged/skipped; window boundaries correct | L6 | ✅ Complete — merged (PR #14) |
| P4 | Mine Apriori per time window; match rules across windows by antecedent+consequent hash | `src/time_compare.py`, `tests/test_time_compare.py` | Rules mined per window with same thresholds; cross-window matching works | P3 | ✅ Complete — merged (PR #16); window `min_support=0.025` |
| P5 | Label rule lifecycle: stable, emerging, fading, seasonal | `src/time_compare.py`, `tests/test_time_compare.py` | Each rule labeled correctly based on presence across periods | P4 | ✅ Complete — merged (PR #18) |
| P6 | Optional FP-Growth comparison on same windows; document runtime differences | `src/mining.py`, `src/time_compare.py`, `tests/test_mining.py`, `tests/test_time_compare.py`, `docs/fp_growth_comparison.md` | FP-Growth runs optionally; runtime vs Apriori documented | P5 | ✅ Complete — merged via PR #19; Apriori remains default |
| P7 | Precompute per-window rule store for offline caching | `src/time_compare.py`, `data/precomputed_rules.json`, `src/app.py`, `tests/test_time_compare.py`, `tests/test_app.py`, `docs/precomputed_store.md` | Precomputed rules loadable via cache; app-side cached loader replaces live mining | P6 | ✅ Complete — merged via PR #31 |
| P8 | Time-window rule comparison report: stable/emerging/fading/seasonal distribution across windows | `docs/time_window_report.md`, `tests/test_rule_labels.py` | Rule lifecycle distribution documented; labels verified against windows | P7 | ✅ Complete — 17 tests; labels re-verified against window presence |

**Cross-cutting responsibilities (Pragathi):**
- Owns association rule mining and time-aware comparison
- Defines rule output contract that Khushi (recommender) and S B Adhya (Rules tab) depend on
- Coordinates time-window labels with Khushi (evaluation) and S B Adhya (Time Compare tab)

---

## Khushi K Kantaria (4JK24CS056) — `feat/khushi`

| PR | Content | Files | Acceptance | Depends on | Status |
|----|---------|-------|------------|------------|--------|
| K1 | Design recommender contract: cart items input → ranked suggestions + plain-language explanation text | `src/recommender.py`, `docs/recommender_contract.md` | Input/output contract defined; cart matching logic specified | — | ✅ Complete — merged to main (PR #6) |
| K2 | Implement antecedent matching: find rules whose full antecedent is in cart; exclude products already in cart | `src/recommender.py`, `tests/test_recommender.py` | Antecedent fully present in cart triggers match; cart items excluded from suggestions | P2 | ✅ Complete — merged via PR #10 |
| K3 | Rank candidates by lift or confidence; generate explanation sentence per suggestion | `src/recommender.py`, `tests/test_recommender.py` | Suggestions ranked; explanation sentence built from real rule metrics | P6 | ✅ Complete — merged via PR #23 |
| K4 | Build popularity-based fallback for cold-start (no matching rules) | `src/recommender.py`, `tests/test_recommender.py` | Fallback returns top-K most popular products when no rule matches cart | K3 | ✅ Complete — merged via PR #24; neutral non-rule Suggestion fields documented in contract §3.4 |
| K5 | Time-split holdout: train on earlier period, test on later period | `src/evaluation.py`, `tests/test_evaluation.py` | Chronological split enforced; no future leakage into training | P7 | ✅ Complete — merged via PR #27; uses P2/P3 on main (P7 cache not required for core split) |
| K6 | Hide one item per eligible test basket; recommend top-K; compute hit rate @ K | `src/evaluation.py`, `tests/test_evaluation.py` | Hit rate @ K computed correctly | K5 | ✅ Complete — merged via PR #30; leave-one-out per eligible basket |
| K7 | Compare hit rate @ K vs most-popular-products baseline | `src/evaluation.py`, `tests/test_evaluation.py` | Baseline comparison computed; results documented (illustrative only unless computed) | K6 | ✅ Complete — merged via PR #32; `evaluate()` returns both rates |
| K8 | Unit-test recommender logic with rule fixtures | `tests/test_recommender.py` | All recommender unit tests pass | K4 | ✅ Complete — merged via PR #34; 138 recommender tests pass |

**Cross-cutting responsibilities (Khushi):**
- Owns cart recommender and hit-rate evaluation
- Defines recommendation output contract that S B Adhya (Recommend tab) depends on
- Coordinates evaluation baseline with Pragathi (time windows) and S B Adhya (Evaluation tab)

---

## S B Adhya (4JK24CS103) — `feat/sba`

| PR | Content | Files | Acceptance | Depends on | Status |
|----|---------|-------|------------|------------|--------|
| S1 | Scaffold Streamlit project; basic app layout; file uploader; sidebar for mining thresholds | `src/app.py`, `streamlit_app.py` | App runs locally; uploader accepts CSV/Excel; sidebar sliders functional | L1 | ✅ Complete — merged via PR #13; uploader + column-mapping shell + thresholds aligned to `mining.py` defaults; `tests/test_app.py` passing |
| S2 | Build Explore tab UI: top products, basket size distribution, sales over time (Plotly) | `src/app.py` | Explore tab displays charts from cleaned data | L4 | ✅ Complete — `feat/sba`: KPIs + 3 Plotly charts from cached `clean_data()` output; helpers `top_products`/`basket_sizes`/`sales_over_time` tested in `tests/test_app.py` |
| S3 | Build Rules tab UI: rule table with support/confidence/lift metrics | `src/app.py` | Rules tab displays mined rules with metrics | P2 | ✅ Complete — `feat/sba`: Mine-rules button (basket matrix + `mine_rules`, cached), display table via `format_rules_for_display`, StockCode stringification for Excel-sourced codes; `tests/test_app.py` |
| S4 | Build Time Compare tab UI: rule lifecycle labels | `src/app.py` | Time Compare tab shows labeled rules across windows | P6 (waived — see note) | ✅ Complete — `feat/sba`: built on merged P3–P5 outputs in `src/time_compare.py`; P6 (FP-Growth comparison in `src/mining.py`) merged via PR #19. Windows table + lifecycle metrics/chart + filtered labeled-rules table; reproduces P5 UCI counts at defaults |
| S5 | Build Recommend tab UI: cart multiselect + explained suggestions | `src/app.py` | Cart input returns ranked suggestions with explanation text | K4 | ✅ Complete — merged via PR #25; cart multiselect + top-K over cached cleaned/mined session data via Khushi's `recommend()` (rules_to_records + basket-count popularity); rule explanations verbatim, fallback flagged with `—` metrics; `tests/test_app.py` |
| S6 | Build Evaluation tab UI: hit-rate @ K chart vs popularity baseline | `src/app.py` | Evaluation tab shows hit-rate comparison | K7 | ✅ Complete — merged via PR #35; cached `build_holdout` (train-only mining, Apriori/FP-Growth selector) + Khushi's `evaluate()`; metrics, grouped chart, per-case details; measured on bundled UCI (3.1% vs 1.7% @ K=5, ~10 min full run disclosed in tab); `tests/test_app.py` |
| S7 | Connect all 5 tabs; add caching; lazy-load on "Mine" click | `src/app.py`, `src/utils.py` | All tabs connected; caching active; app runs without crashing | L8 + P8 + K7 | ✅ Complete — `feat/sba` (PR pending): `main()` cleans mapped data once and shares it with all tabs via `src/utils.py` fingerprint sync (data change invalidates downstream results); `@st.cache_data` on label map, popularity, Explore aggregates and `evaluate()` (in addition to load/clean/basket/mine/windows/holdout); sidebar **Mine** button + per-tab run buttons are the only mining triggers; Time Compare wired to P7 precomputed store (`tc_use_precomputed`, provenance shown, never presented as mined from the uploaded file); `tests/test_app.py` S7 AppTests + `tests/test_utils.py`; verified on bundled UCI (524,878 cleaned rows, sidebar Mine reproduces 62 rules) |
| S8 | Dashboard polish; `session_state` for UI state; final UI review | `src/app.py`, `src/utils.py` | UI polished; state preserved across interactions | S7 | ✅ Complete — `feat/sba` (PR pending): `plotly_white` theme, pipeline-status footer + sidebar About panel, same-run-fresh Mine/status state (sidebar renders after cleaning sync; status footer after tabs), cart pruning on data change, in-UI error boundaries for cleaning/mining/recommend, CSV downloads on Time/Recommend/Evaluation tabs; S8 AppTests + utils tests; re-verified on bundled UCI (524,878 cleaned rows, 62 rules — no computed results changed) |
| S9 | Finalize written report and PPT slides; rehearse live demo | `docs/report.md`, `docs/slides.pptx` | Report and slides complete; demo rehearsed; honesty rule applied | All tasks complete | ✅ Complete — merged via PR #39: `docs/report.md` (measured UCI results throughout, synthetic fixtures labelled), 12-slide `docs/slides.pptx` via reproducible `docs/build_slides.py` (+python-pptx in requirements) with speaker notes, `docs/demo_rehearsal.md` 10-minute script + `docs/demo_sample.csv` synthetic fallback; rehearsed live via AppTest (524,878 cleaned, 62 rules, 1,286 precomputed-labelled, cart 22698→22697/22699 lift 18.39, POST fallback) and server smoke 200. S10 formal honesty pass next |
| S10 | Apply honesty rule: mark unfinished items as "designed/will build"; only demo working features | `docs/slides.pptx` | Presentation marks unfinished work appropriately; no unproduced results claimed | S9 | ✅ Complete — `feat/sba` (PR pending): audit of report/slides/demo script against measured sources — fixed stable-vs-every-window (5 labelled stable ≥9/12, only 3 in all 12), "~158,600 unique rules" unit, qualified generic-mapping claims to verified fixtures; explicit NOT-built labelling for future-scope items; evidence register (report Appendix D + demo honesty register); slides regenerated and grep-verified. Demo shows only working features (live / snapshot / recorded / synthetic each labelled) |

**Cross-cutting responsibilities (S B Adhya):**
- Owns Streamlit interface, documentation, report, and slides
- Integrates all backend outputs into the dashboard
- Final integration approval owner for full-dashboard PRs
- Honesty rule enforcement in demos

---

## Shared-File Coordination

| Shared file | Final owner | Rule |
|-------------|-------------|------|
| `src/app.py` | S B Adhya | Wires all tab handlers and caching. Others export isolated modules; do not rewrite entry point or tab registration. |
| `src/mining.py` | Pragathi | Owns mining logic. Others consume rule output; no one replaces the mining core wholesale. |
| `src/cleaning.py` | Likhith | Owns cleaning pipeline. All downstream depend on cleaned output; no one modifies without Likhith's review. |
| `src/basket_matrix.py` | Likhith | Owns matrix construction. Pragathi mines from it; S B Adhya reads metadata. |
| `src/recommender.py` | Khushi | Owns recommender. Pragathi supplies rules; S B Adhya builds UI. |
| `src/evaluation.py` | Khushi | Owns evaluation. Pragathi supplies time windows; S B Adhya displays hit-rate charts. |
| `requirements.txt` | S B Adhya (all propose) | All propose additions; S B Adhya consolidates and approves final list. |
| `tests/` | All members | Each adds tests for their own code; integration tests added in Week 5 by S B Adhya. |

---

## Dependency and Integration Sequence

### Phase A — Before Any Coding (Contracts First)

| # | Contract | Owner | Must Include | Status |
|---|----------|-------|--------------|--------|
| 1 | Data schema & column mapping | Likhith proposes; all approve | UCI columns, mapped names, data types, missing value handling | Draft |
| 2 | Cleaning output schema | Likhith proposes; all approve | Row counts before/after, removed row reasons, StockCode→Description mapping | Draft |
| 3 | Rule output schema | Pragathi proposes; all approve | Antecedent, consequent, support, confidence, lift, rule ID | Draft |
| 4 | Time-window schema | Pragathi proposes; all approve | Window boundaries, min basket count, rule lifecycle labels | Draft |
| 5 | Recommender output schema | Khushi proposes; all approve | Cart input, ranked suggestions, explanation sentence format | Draft |
| 6 | Evaluation output schema | Khushi proposes; all approve | Train/test split, hit rate @ K, baseline comparison | Draft |
| 7 | Streamlit UI contract | S B Adhya proposes; all approve | Tab layout, sidebar thresholds, caching strategy, error handling | Draft |

### Phase B — Implementation Order with Dependencies

| Step | PR | Owner | Depends On |
|------|-----|-------|------------|
| 1 | L1 | Likhith | None |
| 2 | S1 | S B Adhya | L1 |
| 3 | L2, L3 | Likhith | L1 |
| 4 | P1 | Pragathi | None |
| 5 | P2 | Pragathi | L4 |
| 6 | K1, K2 | Khushi | P2 |
| 7 | S2, S3 | S B Adhya | L4, P2 |
| 8 | L4, L5 | Likhith | L3 |
| 9 | P3, P4, P5 | Pragathi | L6 |
| 10 | K3, K4, K5 | Khushi | P6 |
| 11 | K6, K7 | Khushi | K5 |
| 12 | S4, S5, S6 | S B Adhya | P6, K7 |
| 13 | P7, P8 | Pragathi | P6 |
| 14 | L7, L8 | Likhith | L6 + P2 |
| 15 | S7, S8 | S B Adhya | L8 + P8 + K7 |
| 16 | S9, S10 | S B Adhya | All complete |

---

## PR Lifecycle

1. Person creates their feature branch from `main` (`feat/likhith`, `feat/pragathi`, `feat/khushi`, or `feat/sba`)
2. Person completes the assigned task codes on their branch, commits
3. Person syncs branch with latest `main` and runs relevant tests (`pytest tests/`)
4. Person opens one PR targeting `main` with task codes listed, updated status, and verification notes
5. Required reviewers review and approve (or request changes)
6. Branch owner addresses feedback
7. After approvals, the branch owner merges their own PR into `main`
8. Branch owner deletes the feature branch
9. Next dependent PR can now merge

---

## Conflicts and Risks

| Risk | Description | Mitigation |
|------|-------------|------------|
| **Integration bottleneck** | S B Adhya's full integration (S7) blocks on L8, P8, K7. | CP6 review early; precompute rule stores (P7) to decouple mining from UI |
| **Shared-file collisions** | Multiple members touch `src/app.py`, `src/mining.py`, `requirements.txt`. | S B Adhya owns final `app.py` merge; isolated modules; one requirements consolidation |
| **Apriori memory blow-up** | 541k rows × thousands of products can exhaust RAM on 8 GB laptop. | Aggressive rare-product filtering (L4); max itemset length cap; optional FP-Growth (P6) |
| **Streamlit reruns** | Every interaction re-executes the script. | `@st.cache_data`/`@st.cache_resource` (S7); lazy-load on "Mine" click; precompute offline (P7) |
| **Nothing built by deadline** | 6 weeks is tight for a team of 4. | Week-by-week scope lock; MVP defined (upload → clean → mine static rules → one recommendation) |
| **No test results** | All validation is "planned," not measured. | Unit-test fixtures on known baskets (Tea→Biscuits); before/after cleaning row counts observable |
| **Cold-start recommendations** | New products/customers get zero recommendations. | Popularity-based fallback (K4) |
| **Honesty rule violations** | Team might claim unproduced results. | S B Adhya enforces; PRs must note "illustrative only" for unverified results |

---

## Unresolved / Pending

- Report and slides not started (S9, S10 pending)
- `requirements.txt` consolidated
- Team member GitHub usernames added as collaborators
- No branch protection rules configured on `main`

---

## Weekly PR Schedule

| Week | PR Deadline | Target Branch | Focus | Owners |
|------|-------------|---------------|-------|--------|
| 1 | End of Week 1 | `main` | Repo setup, data inspection, UI shell | Likhith, S B Adhya |
| 2 | End of Week 2 | `main` | Cleaning complete (L2), Basket matrix complete (L3-L4) | Likhith |
| 3 | End of Week 3 | `main` | Basket matrix, time windows, recommender logic | Likhith, Pragathi, Khushi |
| 4 | End of Week 4 | `main` | FP-Growth (opt), evaluation, UI tabs | Pragathi, Khushi, S B Adhya |
| 5 | End of Week 5 | `main` | Full integration, caching, smoke tests | All |
| 6 | Before demo | `main` | Report, slides, final polish (no new features) | S B Adhya |

---

## Honesty Rule (Presentation)

Per the presentation prep guide: only demo what is actually built. Mark unfinished items as "we have designed" / "we will build." Do not quote results you have not produced (e.g., no claimed UCI hit-rate numbers unless actually computed).

---

*Last updated: 2026-12-10 — L1–L8, P1–P8, K1–K8, S1–S9 complete/merged (through PR #39); S10 implemented on `feat/sba` (PR pending) — all member tasks complete once merged.*
