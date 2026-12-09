# Retail Basket Intelligence

## What This Is

Retail Basket Intelligence is a college mini-project (BCS586) by a team of four at AJ Institute of Engineering & Technology, Mangaluru. It is a Streamlit web application that reads retail transaction data (CSV/Excel), cleans it, discovers products that customers buy together using Market Basket Analysis (Apriori, optional FP-Growth), tracks how those patterns change over time, and recommends products for a customer's cart with plain-language explanations built from real rule metrics (support, confidence, lift).

## Core Value

Turn raw retail invoices into clear, trustworthy decisions about what to sell together — discover co-purchase patterns, track whether they are stable/emerging/fading/seasonal, explain every cart recommendation, and validate suggestions with a time-split hit rate against a popularity baseline. Works on any retailer's file through generic column mapping; demonstrated on the UCI Online Retail dataset (541,909 records, UK online gift retailer, Dec 2010–Dec 2011).

## Requirements

### Active (v1 / 6-week mini project)

- [x] **DATA-01**: Generic column mapping for any retail CSV/Excel (invoice, product, date, quantity, price)
- [x] **DATA-02**: Cleaning pipeline — remove missing keys, cancelled invoices, non-positive qty/price, duplicates
- [x] **MINING-01**: Static Apriori mining with support/confidence/lift; optional FP-Growth comparison
- [x] **MINING-02**: Time-aware rule comparison — stable, emerging, fading, seasonal labels across equal-length windows
- [x] **REC-01**: Explainable cart recommender — antecedent matching, ranked suggestions, plain-language explanations
- [ ] **EVAL-01**: Time-split hit-rate evaluation vs most-popular baseline

### Deferred from active v1

None — all six requirements are in scope for the 6-week delivery.

### Out of Scope

| Feature | Reason |
|---------|--------|
| Customer-level personalization | Future scope; v1 is basket-level only |
| Demand forecasting | Not part of market basket analysis core |
| Stock-out / expiry risk | Operational planning, not association mining |
| Chatbot / natural-language interface | Future scope |
| Multi-store redistribution | Not required for single-retailer demo |
| Real-time incremental learning | Batch re-mine on new file upload |

## Context

- Retailers collect huge transaction volumes but rarely turn them into decisions
- Existing basket analysis tools stop at a list of rules — no time-awareness, no explanations, no proof of quality
- Tools are often hard-coded to one dataset's column names
- Real transaction data is messy (cancellations, returns, missing IDs, inconsistent descriptions)
- Team of four, 6 weeks, weekly lecturer progress reports, live demo, written report

## Constraints

| Constraint | Detail |
|------------|--------|
| [Tech stack] | Python 3.9+, Pandas, NumPy, mlxtend, Plotly, Streamlit, openpyxl |
| [Dataset] | UCI Online Retail (Dataset 352, DOI: 10.24432/C5BW33) — demonstration dataset; generic column mapping for any retail file |
| [Hardware] | Ordinary laptop with 8 GB RAM (sufficient when rare products filtered first) |
| [Timeline] | 6 weeks, team of four, weekly progress reports |
| [Honesty rule] | Only demo what is built; mark unfinished items as "designed / will build"; never quote results not produced |
| [Team roles] | Likhith (data prep), Pragathi (mining), Khushi (recommender/eval), S B Adhya (UI/docs) |

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Apriori as explainable baseline; FP-Growth optional | Apriori is transparent and easy to explain to lecturers; FP-Growth added as comparison | — |
| StockCode as product key | One product can have several descriptions; StockCode is stable | Description lookup retained for display |
| Generic column mapping | Makes tool reusable by any retailer, not locked to UCI | Upload + map step before cleaning |
| Time-aware comparison | Buying behaviour changes with seasons/promotions; static rules age | Equal-length windows, stable/emerging/fading/seasonal labels |
| Explainable recommendations | Black-box suggestions are hard to trust; business users need reasons | Trigger items + support/confidence/lift per suggestion |
| Time-split hit-rate vs popularity baseline | Rules must predict future purchases, not just describe past | Chronological holdout; no random split |
| Streamlit dashboard | Fast, demo-able web UI for college presentation | 5 tabs: Explore, Rules, Time Compare, Recommend, Evaluation |

---

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition:**
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Confirm in Active
3. New requirements emerged? → Add to Active or Deferred
4. Decisions to log? → Add to Key Decisions

**After each milestone:**
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?