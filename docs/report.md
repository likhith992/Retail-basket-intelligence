# Retail Basket Intelligence

## Time-Aware and Explainable Market Basket Analysis

**BCS586 — Mini Project**
**AJ Institute of Engineering & Technology, Mangaluru**
**December 2026**

| Team member | USN | Role |
|---|---|---|
| Likhith M Shetty | 4JK24CS063 | Data Preparation & Pipeline Foundation |
| Pragathi M Prabhu | 4JK24CS082 | Association Rule Mining & Time Analysis |
| Khushi K Kantaria | 4JK24CS056 | Cart Recommender & Hit-Rate Evaluation |
| S B Adhya | 4JK24CS103 | Streamlit Interface & Documentation |

---

## Abstract

Retailers record every transaction but rarely turn those records into decisions about what to sell together. This project builds a Streamlit web application that turns raw retail invoices into clear, trustworthy decisions: it cleans a retail CSV/Excel file through a generic column-mapping step (demonstrated on the UCI headers and on synthetic alias-header fixtures such as `SKU`/`Qty`/`Date`), discovers products that customers buy together with Apriori association-rule mining (support, confidence and lift), tracks whether those patterns are **stable, emerging, fading or seasonal** across equal-length time windows, recommends products for a customer's cart **with a plain-language explanation built from real rule metrics**, and validates the recommendations with a **chronological (time-split) hit-rate evaluation** against a most-popular-products baseline.

The system is demonstrated on the UCI Online Retail dataset (541,909 transactions, Dec 2010 – Dec 2011), where the full pipeline cleans 524,878 valid rows, mines 62 static rules at the default thresholds, labels 1,286 time-aware rules across 12 windows (5 stable, 89 emerging, 57 fading, 1,135 seasonal), and scores a measured hit rate @ 5 of 3.1% for rule-based recommendations versus 1.7% for the popularity baseline. Every number in this report was produced by running the system on the bundled dataset, except where a synthetic test fixture is explicitly identified as such (the team's honesty rule: nothing illustrative is presented as measured).

**Keywords:** market basket analysis, association rules, Apriori, FP-Growth, temporal rule mining, recommender systems, hit-rate evaluation, Streamlit.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Objectives and Scope](#2-objectives-and-scope)
3. [Dataset and Data Preparation](#3-dataset-and-data-preparation)
4. [System Architecture](#4-system-architecture)
5. [Basket Matrix and Static Rule Mining](#5-basket-matrix-and-static-rule-mining)
6. [Time-Aware Rule Comparison](#6-time-aware-rule-comparison)
7. [Explainable Cart Recommender](#7-explainable-cart-recommender)
8. [Evaluation: Time-Split Hit Rate vs Popularity Baseline](#8-evaluation-time-split-hit-rate-vs-popularity-baseline)
9. [User Interface](#9-user-interface)
10. [Testing and Validation](#10-testing-and-validation)
11. [Results Summary and Discussion](#11-results-summary-and-discussion)
12. [Limitations and Future Work](#12-limitations-and-future-work)
13. [Conclusion](#13-conclusion)
- [Appendix A: How to Run](#appendix-a-how-to-run)
- [Appendix B: Live Demo Guide](#appendix-b-live-demo-guide)
- [Appendix C: Team Task Traceability](#appendix-c-team-task-traceability)
- [Appendix D: Honesty and Evidence Register (S10)](#appendix-d-honesty-and-evidence-register-s10)
- [References](#references)

---

## 1. Introduction

### 1.1 Problem statement

A supermarket or online gift retailer collects hundreds of thousands of invoice lines, yet typical business-intelligence tools stop at totals: revenue by day, units by product. Questions that actually change merchandising decisions remain unanswered:

- Which products are bought *together*, and how strong is the evidence?
- Is a co-purchase pattern a durable habit, a passing fad, or a seasonal spike?
- Given what is already in a customer's cart, what should we suggest next — and *why*?
- Do those suggestions actually predict future baskets better than simply pushing the most popular items?

Existing basket-analysis tools usually answer only the first question, hard-code one dataset's column names, show a raw list of rules with no temporal context, and offer no proof that recommendations work.

### 1.2 Proposed system

Retail Basket Intelligence addresses all four questions in one dashboard:

1. **Upload and map** — any retail CSV/Excel file is mapped to the five required fields (invoice, product, date, quantity, price) plus optional description/customer/country.
2. **Clean** — invalid rows are removed with a visible before/after accounting.
3. **Mine** — a Boolean invoice × product matrix feeds Apriori; every rule carries support, confidence and lift. FP-Growth is available as an optional comparison miner.
4. **Track over time** — rules are re-mined in equal-length windows, matched across windows, and labelled stable / emerging / fading / seasonal.
5. **Recommend** — a cart is matched against mined rules; suggestions are ranked and explained in plain language with the rule's real metrics, with a popularity fallback for cold-start carts.
6. **Evaluate honestly** — a chronological train/test split measures hit rate @ K against a most-popular baseline: rules must predict the *future*, not just describe the past.

### 1.3 Core value

> Turn raw retail invoices into clear, trustworthy decisions about what to sell together — discovering co-purchase patterns, tracking whether they are stable, emerging, fading or seasonal, explaining every cart recommendation, and validating suggestions with a time-split hit rate against a popularity baseline.

---

## 2. Objectives and Scope

### 2.1 Requirements (v1 — all six in scope)

| ID | Requirement | Where implemented |
|---|---|---|
| DATA-01 | Generic column mapping for any retail CSV/Excel | `src/data_loading.py`, mapping UI in `src/app.py` |
| DATA-02 | Cleaning pipeline (missing keys, cancelled invoices, non-positive qty/price, duplicates) with before/after counts | `src/cleaning.py` |
| MINING-01 | Static Apriori with support/confidence/lift; optional FP-Growth comparison | `src/mining.py` |
| MINING-02 | Time-aware comparison: stable/emerging/fading/seasonal labels across equal-length windows, precomputed for dashboard speed | `src/time_compare.py`, `data/precomputed_rules.json` |
| REC-01 | Explainable cart recommender: antecedent matching, ranked suggestions, plain-language explanations, popularity fallback | `src/recommender.py` |
| EVAL-01 | Time-split hit-rate evaluation vs most-popular baseline | `src/evaluation.py` |

### 2.2 Out of scope (deliberate)

Customer-level personalisation (v1 is basket-level), demand forecasting, stock-out/expiry risk, a chatbot interface, multi-store redistribution, and real-time incremental learning (mining is batch, re-run on demand). **None of these is implemented in v1, and none is demoed or claimed anywhere in the system, slides or demo script (S10 honesty pass)** — they are recorded as future scope, not quietly dropped.

### 2.3 Constraints

Python 3.9+ with Pandas, NumPy, mlxtend, Plotly, Streamlit and openpyxl; an ordinary 8 GB laptop (hence aggressive rare-product filtering before mining); a six-week, four-person schedule with weekly lecturer progress reports and a final live demo.

---

## 3. Dataset and Data Preparation

### 3.1 Dataset

The demonstration dataset is the **UCI Online Retail** dataset (Dataset 352, DOI: 10.24432/C5BW33): 541,909 transaction lines from a UK online gift retailer, December 2010 – December 2011.

| Column | Meaning | Role in this system |
|---|---|---|
| `InvoiceNo` | Invoice identifier (`C` prefix = cancellation) | Basket (row) key |
| `StockCode` | Product code | **Product key** (stable; descriptions vary) |
| `Description` | Free-text product name | Display label, via lookup table |
| `Quantity` | Units on the line | Explore aggregates |
| `InvoiceDate` | Timestamp | Time windows, holdout split |
| `UnitPrice` | Price per unit | Revenue aggregates |
| `CustomerID`, `Country` | Optional fields | Carried through mapping |

Because the mapping step is generic, the same pipeline is designed to run on any retailer's file that provides the required fields — verified here on the UCI headers and on synthetic alias-header fixtures (a retailer's untested format would first go through the same mapping screen). UCI is the demonstration dataset, not a hard-coded assumption. Uploaded headers such as `SKU`, `Qty`, `Date`, `Price` are auto-suggested via case/punctuation-insensitive aliases and can be corrected before anything is mined.

### 3.2 Cleaning pipeline and measured effect

Four deterministic rules (Likhith, L2) run in order on the mapped data:

1. Drop rows with any missing required key.
2. Drop cancelled invoices (`InvoiceNo` starting with `C`).
3. Drop rows with non-positive quantity or unit price.
4. Drop exact duplicate rows.

Measured on the bundled UCI file (also shown live in the Explore tab):

| Step | Rows removed | Rows remaining |
|---|---|---|
| Raw file | — | 541,909 |
| Missing required keys | 0 | 541,909 |
| Cancelled invoices | 9,288 | 532,621 |
| Non-positive quantity/price | 2,517 | 530,104 |
| Duplicates | 5,226 | 524,878 |
| **Cleaned dataset** | **17,031 (3.1%)** | **524,878** |

A `StockCode → Description` lookup (L3) keeps the most frequent description per code as the display label and logs conflicts where one code carries several descriptions; the code remains the product key everywhere downstream. After cleaning there are 3,922 distinct StockCodes.

**Data-quality caveat found during analysis:** quantity-ranked “top products” are skewed by a small number of very large wholesale lines — e.g. product `23843` shows 80,995 units in a *single* basket. The Explore tab therefore shows quantity alongside revenue, basket count and line count, which is the honest way to read “popular”: by baskets, the most recurring products are `85123A` WHITE HANGING HEART T-LIGHT HOLDER (2,198 baskets) and `85099B` JUMBO BAG RED RETROSPOT (2,089 baskets).

---

## 4. System Architecture

```
Retail CSV/Excel ──► Column mapping ──► Cleaning ──► Basket matrix ──┬─► Static Apriori/FP-Growth ──► Rules tab
                                                                      ├─► Window mining + lifecycle labels ──► Time Compare tab
                                                                      ├─► Recommend (match + rank + explain / fallback) ──► Recommend tab
                                                                      └─► Time-split evaluation (train rules, hit rate @ K) ──► Evaluation tab
Explore tab reads the same cleaned frame (KPIs, top products, basket sizes, daily sales).
```

Design choices that keep the system coherent:

- **Contracts first.** The rule output schema (`docs/rule_schema.md`), the recommender contract (`docs/recommender_contract.md`), the data/cleaning schemas and the Streamlit UI contract were agreed before integration, so each member's module has a stable input/output shape.
- **One shared cleaned dataset.** The dashboard cleans the mapped frame once and shares it with all five tabs through session state; changing the mapped data invalidates downstream results so tabs can never show another file's rules (S7).
- **Lazy, cached heavy work.** Nothing mines on page load or on mapping. Mining, window comparison, recommendation and evaluation run only from their buttons (including a sidebar **Mine** button), and every expensive step is `@st.cache_data`-cached because Streamlit re-executes the script on each interaction.
- **Precomputed snapshot for the demo.** The P7 store (`data/precomputed_rules.json`, ~1 MB) holds one verified time-window analysis of the bundled UCI data so the Time Compare tab can display it by reading JSON instead of re-mining — clearly labelled in the UI as a snapshot, never as mined from the user's upload.

---

## 5. Basket Matrix and Static Rule Mining

### 5.1 Basket matrix

Cleaned lines are reshaped into a Boolean invoice × product matrix: one row per invoice, one column per product, `True` where the product is in the basket. To fit an 8 GB laptop, products appearing in fewer than a configurable number of baskets (default 5) are filtered out first: on UCI this reduces 3,922 products to 3,476 and leaves a 19,944 × 3,476 matrix.

### 5.2 Metrics

For a rule *A → B* over baskets:

- **Support** = P(A ∪ B) — how often the pair occurs.
- **Confidence** = P(B | A) — how often B follows A.
- **Lift** = confidence / P(B) — lift > 1 means co-occurrence above chance.

Defaults: min support 0.02, min confidence 0.5, min lift 1.0, max itemset length 3, both exposed as sidebar sliders. A unit fixture with hand-computed values (support 0.10, confidence 0.50, lift 2.0 for Tea → Biscuits) verifies the metric implementation exactly.

### 5.3 Measured static results (bundled UCI, defaults)

**62 rules** are mined; the mining step itself takes under a second (≈0.5 s in the December 2026 verification run; the P6 study measured a 0.81 s median for Apriori over five rounds, matrix construction excluded). The strongest patterns are the “Regency teacup” family:

| Antecedent | Consequent | Support | Confidence | Lift |
|---|---|---|---|---|
| PINK REGENCY TEACUP AND SAUCER (22698) | GREEN (22697) + ROSES (22699) REGENCY TEACUP AND SAUCER | 0.027 | 0.71 | 18.39 |
| PINK (22698) + ROSES (22699) | GREEN (22697) | 0.027 | 0.90 | 17.81 |
| PINK REGENCY TEACUP AND SAUCER (22698) | GREEN REGENCY TEACUP AND SAUCER (22697) | 0.032 | 0.83 | 16.27 |

Reading example: baskets containing the pink teacup also contain the green teacup 83% of the time, a co-occurrence 16× above chance — a concrete bundling/shelving hint, stated as association, not causation.

### 5.4 Apriori vs FP-Growth (optional MINING-01 comparison)

Both miners sit behind the same rule contract and produce **identical** rule tables on UCI; only runtime differs (P6, five timed rounds, matrix construction excluded):

| Workload | Apriori median | FP-Growth median | Ratio |
|---|---|---|---|
| Static (62 rules) | 0.805 s | 1.783 s | FP-Growth 2.22× slower |
| 12 windows (2,046 rows) | 0.837 s | 2.205 s | FP-Growth 2.63× slower |

Apriori therefore remains the default; FP-Growth is selectable in the Evaluation tab's train-miner control and documented in `docs/fp_growth_comparison.md`. (On this dataset size the frequent-itemset counts are small; the comparison is reported as measured, not as a general claim about the algorithms.)

---

## 6. Time-Aware Rule Comparison

Static rules age: a pattern mined over a whole year may be a Christmas spike rather than a habit. The time-aware stage (Pragathi, MINING-02) therefore:

1. Splits the cleaned date range into **equal-length windows** (default 12) and flags windows below a minimum basket count (default 50) as undersized and excluded.
2. Mines each included window separately at a window-appropriate support (default 0.025 — reusing the static 0.02 threshold per window produced ~158,600 *unique* rules across windows in the P4 measurement, because windows have far fewer baskets; the higher default is deliberate and documented).
3. **Matches** rules across windows by antecedent+consequent identity.
4. **Labels lifecycles**: *stable* (present in at least ⌈75%⌉ of included windows — ≥9 of 12 at the default — including both endpoints), *emerging* (absent first, present last), *fading* (present first, absent last), *seasonal* (everything else — the residual, irregular category, a definition the team states explicitly rather than dressing up). Note “stable” does **not** mean present in every window: at defaults, 2 of the 5 stable rules appear in 9 windows, not 12.

Measured on UCI (P4/P5, reproduced identically by the UI at defaults):

| Quantity | Value |
|---|---|
| Windows | 12 (1,122–3,017 baskets each; all included) |
| Rule-window rows mined | 2,046 |
| Unique rules matched | 1,286 |
| Stable | 5 |
| Emerging | 89 |
| Fading | 57 |
| Seasonal | 1,135 |

Only 5 of 1,286 rules earn the *stable* label — present in at least 9 of the 12 windows (≥75%) including both endpoints; of those 5, three appear in all 12 windows and two (the `22726`/`22727` candle pair) in 9. The headline finding is that **most co-purchase patterns are not year-round habits**, which is precisely why time-awareness matters. (An earlier draft of this report conflated “labelled stable” with “present in every window”; the S10 audit corrected it against the P7 store.) The full distribution and definitions are in `docs/time_window_report.md` (P8). For instant display, the P7 store persists this exact result (generated 2026-12-09 from the bundled UCI cleaning, parameters recorded inside the file); the Time Compare tab labels it as a snapshot and warns if the user's current thresholds differ from the store's parameters (`docs/precomputed_store.md`).

---

## 7. Explainable Cart Recommender

The recommender (Khushi, REC-01, contract in `docs/recommender_contract.md`) works in four steps per cart:

1. **Match** — find mined rules whose *entire* antecedent is in the cart; products already in the cart are never suggested.
2. **Rank** — duplicate suggestions from several rules keep the strongest (lift, then confidence); suggestions are ordered by that ranking.
3. **Explain** — each suggestion carries a sentence generated verbatim from the rule's real metrics, e.g. for cart `{22698}` on UCI:

   > “Because 22698 are in your cart, we suggest 22697, 22699. Support: 0.027, Confidence: 0.707, Lift: 18.39.”

   (displayed with descriptions: GREEN/ROSES REGENCY TEACUP AND SAUCER).
4. **Fallback** — if no rule matches (cold start), the most popular products by basket count are suggested, explicitly flagged as popularity fallback with “—” instead of fake metrics. Verified example: cart `{POST}` falls back to `85123A`, `85099B`, `22423` in basket-count order.

Trust is the design goal: a business user can see *which* trigger items fired, *how often* the pattern occurs, and *how surprising* it is — and can tell rule-based suggestions from cold-start filler at a glance.

---

## 8. Evaluation: Time-Split Hit Rate vs Popularity Baseline

A recommender that only describes the past may not predict the future, so the system validates it chronologically (Khushi, EVAL-01):

1. **Split by time, never randomly:** the earlier 70% of the date range trains; the later 30% is the test period. No future transactions leak into training rules.
2. **Leave-one-out probing:** for every test basket with ≥2 products, one item is hidden, the cart (the rest) is recommended-for at top-K, and a *hit* is scored when the hidden item is in the top-K.
3. **Baseline:** the identical protocol with most-popular-on-train recommendations instead of rule-based ones.

Measured on the full bundled UCI at defaults (train fraction 0.7, K = 5, sidebar thresholds, frequency ≥ 5; 75 train rules):

| Method | Hits / cases | Hit rate @ 5 |
|---|---|---|
| Rule-based recommender | 6,953 / 224,057 | **3.1%** |
| Most-popular baseline | 3,834 / 224,057 | **1.7%** |

over 7,368 eligible test baskets. Interpretation, stated carefully: on this dataset and split, rule-based suggestions hide-and-seek the held-out item about **1.8× as often** as popularity alone — evidence the mined rules carry predictive signal beyond “sell what is popular”. The absolute rates are low because predicting one exact held-out item from a basket among 3,476 products is intrinsically hard; the *comparison on identical cases* is the meaningful result. The full-UCI evaluation took ≈609 s when measured, so the tab discloses that cost up front and it is **not** re-run live during the demo (recorded numbers are attributed as recorded; a tiny synthetic fixture evaluates in seconds for a live demonstration, labelled synthetic).

---

## 9. User Interface

A single Streamlit dashboard (`src/app.py`, entered directly or via the root `streamlit_app.py` shim) with a sidebar and five tabs:

| Tab | Contents |
|---|---|
| **Explore** | Cleaning accounting, KPIs (rows, invoices, products, date range), top products, basket-size distribution, daily sales-over-time (Plotly) |
| **Rules** | On-demand Apriori mining at sidebar thresholds; rule table with descriptions and support/confidence/lift; CSV download; staleness warning when thresholds change after mining |
| **Time Compare** | Window table (incl. excluded windows), lifecycle counts/chart, filterable labelled-rules table, CSV download; live mining **or** the clearly-labelled P7 precomputed snapshot |
| **Recommend** | Cart multiselect (searchable, description-labelled) + top-K; ranked suggestions with verbatim contract explanations; fallback clearly flagged; CSV download |
| **Evaluation** | Train-miner (Apriori/FP-Growth), train-fraction and K controls; hit-rate @ K vs baseline metrics and chart, split periods, per-case details table + download |

Sidebar: data uploader (CSV/Excel) with optional bundled-UCI checkbox, column-mapping controls in the main panel, mining-threshold sliders, a **Mine** button that runs static mining once for both the Rules and Recommend tabs, live status captions, and an About panel. A pipeline-status footer summarises source, cleaned size and which results are ready. S8 polish added a consistent chart theme, in-UI error messages instead of tracebacks (e.g. non-numeric quantity), cart pruning when the dataset changes, and CSV downloads on every result tab.

Verified end-to-end behaviour on the bundled file: tick “Use bundled UCI dataset” → apply mapping (541,909 → 524,878 rows) → sidebar **Mine** → 62 rules → cart `22698` recommends the green/roses teacups with lift 18.39 → Time Compare precomputed shows 1,286 labelled rules. No mining happens on load or on mapping; every heavy step is button-triggered and cached.

---

## 10. Testing and Validation

431 tests are collected (December 2026). The suite is layered:

| Area | Tests | What is checked |
|---|---|---|
| `test_recommender.py` | 138 | Matching, exclusion, ranking, explanations, fallback (K2–K4, K8 fixtures) |
| `test_app.py` | 68 | Pure UI helpers plus Streamlit `AppTest` flows for every tab (S1–S8 acceptance) |
| `test_time_compare.py` | 57 | Windows, per-window mining, matching, labels, P7 store (P3–P7) |
| `test_evaluation.py` | 51 | Chronological split/no-leakage, hit rate @ K, baseline (K5–K7) |
| `test_mining.py` | 44 | Apriori/FP-Growth, exact Tea → Biscuits fixture metrics (P2/P6) |
| `test_pipeline.py` | 27 | End-to-end load→clean→matrix→mine smoke tests (L5–L8) |
| `test_rule_labels.py` | 17 | Lifecycle definitions against window presence (P8) |
| `test_utils.py` | 12 | S7/S8 session-state integration helpers |
| `test_basket_matrix.py` | 10 | Matrix shape/values, rare-product filter, StockCode lookup (L3–L4) |
| `test_cleaning.py` | 7 | Each cleaning rule and the report accounting (L2) |

Validation beyond unit fixtures: every stage was also measured on the full UCI file (cleaning counts §3, 62 static rules §5, window/lifecycle counts §6, recommender examples §7, hit rates §8, UI AppTest on the bundled file §9), and the UI numbers were cross-checked against the backend measurements (e.g. the Time Compare tab reproduces the P5 counts exactly at defaults).

**Known environment caveat (stated honestly):** two `test_pipeline` tests assert the presence of a local `data/online_retail.csv`, which is gitignored and absent on the machine used for the final verification; they fail at that existence assertion before any pipeline code runs. All other 428 tests pass (1 skipped). This is a dataset-availability issue in this checkout, not a hidden code failure — the equivalent pipeline paths are exercised on the bundled XLSX by the AppTest flows.

---

## 11. Results Summary and Discussion

| Question | Answer produced by the system (bundled UCI) |
|---|---|
| What sells together? | 62 rules at defaults; strongest: Regency teacup family, lift up to 18.39 |
| Which patterns endure? | Only 5 of 1,286 rules are labelled stable (≥9 of 12 windows incl. endpoints); just 3 appear in all 12 |
| What is emerging/fading? | 89 emerging, 57 fading — assortment attention should follow drift, not the yearly average |
| What do I suggest for this cart? | Ranked, explained suggestions (e.g. `22698 → 22697, 22699`, lift 18.39), with honest popularity fallback |
| Do suggestions beat popularity? | Yes on this split: hit rate @ 5 3.1% vs 1.7% baseline on identical leave-one-out cases |

The through-line is trustworthiness: rules carry their evidence (support/confidence/lift), time labels carry their definitions, recommendations carry their reasons, and the evaluation carries its protocol. A retailer can therefore act on a stable high-lift rule, watch an emerging one, retire a fading one, and know the recommender was tested against the dumb baseline and won — on this dataset, at these thresholds, with the stated caveats.

---

## 12. Limitations and Future Work

- **Association ≠ causation.** Lift measures co-occurrence; bundling decisions still need margin, stock and experiment data.
- **Seasonal is a residual label** (any non-stable/emerging/fading pattern). A dedicated seasonality model (Fourier terms, year-over-year windows) would sharpen it.
- **Quantity outliers** skew unit-based rankings (§3.2); robust aggregates (basket-count-first ranking, outlier caps) are future work.
- **Description conflicts** are resolved to the most frequent description per StockCode; a curated catalogue mapping would be cleaner for a real retailer.
- **Evaluation cost:** full-UCI leave-one-out evaluation took ≈609 s; sampling cases or vectorising the recommender loop would make live re-evaluation practical.
- **Basket-level only:** no customer-level personalisation, session context beyond the cart, or price/stock awareness — all listed as future scope in §2.2.
- **No statistical-significance testing** of rules (e.g. Fisher-exact screening) survives into v1; support/confidence/lift thresholds are the current guardrails.
- **Snapshot staleness:** the P7 precomputed store is fixed to the bundled UCI cleaning and its recorded parameters; it must be regenerated if the dataset or thresholds change (the UI warns on parameter mismatch).

---

## 13. Conclusion

Retail Basket Intelligence delivers all six v1 requirements as one coherent, demoable system: generic upload and cleaning, static and time-aware association mining with an FP-Growth comparison, an explainable cart recommender with cold-start fallback, and a chronological hit-rate evaluation showing the rules beat a popularity baseline on future baskets. Each stage is unit-tested, each headline number was measured on the full bundled dataset, and the interface keeps heavy computation lazy and cached so the dashboard stays responsive on an ordinary laptop. The team’s honesty rule shaped the result as much as the algorithms did: snapshots are labelled as snapshots, synthetic fixtures as synthetic, recorded runtimes as recorded — because a decision-support tool is only useful if its evidence can be trusted.

---

## Appendix A: How to Run

```bash
git clone https://github.com/likhith992/Retail-basket-intelligence.git
cd Retail-basket-intelligence
pip install -r requirements.txt
streamlit run src/app.py        # or: streamlit run streamlit_app.py
```

Then tick **“Use bundled UCI Online Retail dataset”** in the sidebar, click **Apply column mapping**, and explore the tabs. To use your own file instead, upload a CSV/Excel in the sidebar and correct the suggested column mapping before applying. Tests: `pytest tests/` (note the two `test_pipeline` UCI tests need a local `data/online_retail.csv`; see §10).

## Appendix B: Live Demo Guide

A minute-by-minute script with expected on-screen values, timings, and fallbacks is kept in `docs/demo_rehearsal.md` (rehearsed December 2026). Headline path: bundled dataset → cleaned counts → sidebar **Mine** (62 rules) → top Regency-teacup rule → Time Compare precomputed tick (1,286 labelled rules, 5/89/57/1,135) → Recommend cart `22698` (lift-18.39 explanation) and `POST` (fallback) → Evaluation recorded result (3.1% vs 1.7%, ≈609 s recorded — not re-run live) with the synthetic sample file as the instant live-evaluation fallback.

## Appendix C: Team Task Traceability

| Member | Tasks | Deliverables |
|---|---|---|
| Likhith M Shetty (4JK24CS063) | L1–L8 | Repo/dataset, cleaning pipeline, StockCode lookup, basket matrix, end-to-end pipeline + smoke tests, data-quality report (`docs/data_quality_report.md`) |
| Pragathi M Prabhu (4JK24CS082) | P1–P8 | Rule schema, static Apriori, time windows/matching/lifecycle labels, FP-Growth comparison, P7 precomputed store, P8 time-window report |
| Khushi K Kantaria (4JK24CS056) | K1–K8 | Recommender contract + matching/ranking/explanations/fallback, time-split holdout, hit rate @ K, baseline comparison, fixture tests |
| S B Adhya (4JK24CS103) | S1–S10 | Streamlit scaffold and all five tabs (S1–S6), full integration/caching/lazy Mine (S7), dashboard polish (S8), this report, slides and demo rehearsal (S9), honesty-rule pass (S10) |

## Appendix D: Honesty and Evidence Register (S10)

The S10 pass audited every number and capability claim in this report, the slide deck and the demo script against its source. Each material claim falls in exactly one evidence class:

| Evidence class | Meaning | Claims in this report/slides/demo |
|---|---|---|
| **Live / reproduced (Dec 2026)** | Produced by running the current code on the bundled UCI file during S7–S9 verification | Cleaning 541,909 → 524,878 and per-step removals; matrix 19,944 × 3,476; 62 static rules, top rule lift 18.39; cart `22698` → `22697, 22699`; cart `POST` fallback order; precomputed counts 1,286 (5/89/57/1,135); test totals (431 collected) |
| **Recorded earlier measurement** | Measured once by the owning task, not re-run for the demo; always attributed with its runtime where relevant | Evaluation: hit rate @ 5 = 3.1% vs 1.7%, 6,953 vs 3,834 hits on 224,057 cases, ≈609 s (S6); FP-Growth vs Apriori runtimes and identical outputs (P6); window basket range 1,122–3,017 and “~158,600 unique rules at static 0.02” (P3/P4) |
| **P7 snapshot** | Precomputed once (2026-12-09) from the bundled UCI cleaning at recorded parameters; loaded, not mined, in the demo | Time Compare precomputed option: 12 windows, 2,046 rule-window rows, lifecycle counts. Labelled as a snapshot in the UI, slides and demo script |
| **Synthetic fixture (labelled)** | Hand-built small data used only in unit/AppTests and one clearly-labelled fallback demo path | Tea → Biscuits exact-metric fixture; `docs/demo_sample.csv` (10 rows: rules A↔B/C→A, cart A→B, eval 75%/75% hit @ 1). Never presented as UCI results |

Corrections made by this audit (S10):

- “Stable” ≠ “in every window”: 5 rules are *labelled* stable (≥9/12 windows incl. endpoints); only **3 appear in all 12** (`22699→22697`, `22697→22699`, `22386→85099B`), the other 2 stable rules appear in 9. Earlier wording implying 5-in-every-window was corrected in the report, slides and demo script.
- “~158,600” at the static threshold is a count of **unique** rules (P4), not rule-window rows.
- “Any retailer's file” claims are qualified to *designed for files providing the required fields, verified on UCI headers and synthetic alias fixtures*.

**Not built — do not claim (future scope only):** customer-level personalisation, demand forecasting, stock-out/expiry prediction, chatbot interface, multi-store redistribution, real-time/incremental mining, statistical-significance screening of rules, and any live re-run of the full-UCI evaluation during the presentation. The demo shows only working features; unfinished-scope items are described as “future work”, never demonstrated.

## References

1. UCI Machine Learning Repository. *Online Retail* (Dataset 352). DOI: 10.24432/C5BW33. UK online gift retailer transactions, Dec 2010 – Dec 2011.
2. Agrawal, R., & Srikant, R. (1994). Fast Algorithms for Mining Association Rules. *Proc. VLDB*.
3. Han, J., Pei, J., & Yin, Y. (2000). Mining Frequent Patterns without Candidate Generation. *Proc. ACM SIGMOD*.
4. Raschka, S., et al. *mlxtend* — frequent-pattern mining library (`apriori`, `fpgrowth`, `association_rules`). https://rasbt.github.io/mlxtend/
5. Streamlit documentation — caching (`st.cache_data`), session state, and the AppTest testing framework.
6. Plotly Python documentation — charting used by the Explore/Time/Evaluation tabs.
7. Team design documents in this repository: `docs/rule_schema.md`, `docs/recommender_contract.md`, `docs/data_quality_report.md`, `docs/fp_growth_comparison.md`, `docs/precomputed_store.md`, `docs/time_window_report.md`; planning records in `.planning/`.
