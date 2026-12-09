# Requirements: Retail Basket Intelligence

**Defined:** 2026-11-XX  
**Core Value:** Turn raw retail invoices into clear, trustworthy decisions about what to sell together — with answers based only on actual cleaned transaction data, always explained with real rule metrics (support, confidence, lift), and validated with a time-split hit rate against a popularity baseline.

Six capabilities belong to the first delivery (6-week mini project).

## v1 Requirements

### Data

- [ ] **DATA-01**: Generic column mapping for any retail CSV/Excel
  - Acceptance Criteria:
    1. User uploads a CSV or Excel file
    2. User maps invoice, product, date, quantity, price columns to their file's headers
    3. Invalid or incomplete schema is surfaced with a clear message
    4. Works on UCI Online Retail and any other retail file with the required fields

- [ ] **DATA-02**: Cleaning pipeline
  - Acceptance Criteria:
    1. Drops rows with missing keys (InvoiceNo, StockCode, InvoiceDate, Quantity, UnitPrice)
    2. Drops cancelled invoices (InvoiceNo starts with "C")
    3. Drops non-positive quantity or price
    4. Drops duplicate rows
    5. Before/after row counts are visible in the dashboard
    6. Unit tests pass on known fixtures

### Mining

- [x] **MINING-01**: Static Apriori mining
  - Acceptance Criteria:
    1. Builds Boolean invoice × product basket matrix with rare-product filtering
    2. Runs Apriori with configurable minimum support
    3. Generates association rules with configurable confidence and lift cut-offs
    4. Computes support, confidence, lift for each rule
    5. Unit tests pass on Tea→Biscuits fixture (support=0.10, confidence=0.50, lift=2.0)
    6. FP-Growth available as optional comparison with runtime documented

- [ ] **MINING-02**: Time-aware rule comparison
  - Acceptance Criteria:
    1. Splits date range into equal-length windows (e.g., monthly)
    2. Enforces minimum basket count per window; flags or skips undersized windows
    3. Mines rules per window with same thresholds
    4. Matches rules across windows by antecedent+consequent
    5. Labels each rule: stable, emerging, fading, or seasonal
    6. Results precomputed and cached for dashboard performance

### Recommendation

- [ ] **REC-01**: Explainable cart recommender (K1–K8 complete)
  - Acceptance Criteria:
    1. Finds rules whose full antecedent is in the user's cart
    2. Excludes products already in the cart from suggestions
    3. Ranks candidates by lift or confidence
    4. Generates a plain-language explanation sentence per suggestion (trigger items + support + confidence + lift)
    5. Popularity-based fallback when no rule matches cart (cold-start handling)
    6. Unit tests pass on rule fixtures

### Evaluation

- [x] **EVAL-01**: Time-split hit-rate evaluation (K5 split complete; K6 complete; K7 complete; K8 fixture tests complete)
  - Acceptance Criteria:
    1. Trains on earlier transactions, holds out later period (chronological split)
    2. Hides one item from each eligible test basket
    3. Recommends top-K items and counts a hit when hidden item is in the list
    4. Computes hit rate @ K
    5. Compares against most-popular-products baseline
    6. Documents results honestly (illustrative only unless actually computed)

## Deferred from v1

None — all six requirements are active for the 6-week delivery.

## Out of Scope

| Feature | Reason |
|---------|--------|
| Customer-level personalization | Future scope; v1 is basket-level only |
| Demand forecasting | Not part of association mining core |
| Stock-out / expiry risk | Operational planning |
| Chatbot interface | Future scope |
| Multi-store redistribution | Single-retailer demo |
| Real-time incremental learning | Batch re-mine on new file upload |

## Traceability

| Requirement | Phase | Status |
|-------------|-------|--------|
| DATA-01 | Week 1 | ⬜ Pending |
| DATA-02 | Week 2 | ⬜ Pending |
| MINING-01 | Week 2 | ✅ Complete — P2 and P6 merged |
| MINING-02 | Week 3 | 🟡 In progress — P3–P6 done; P7 cache pending |
| REC-01 | Week 4 | 🟡 In progress — K1–K3 merged; K4 in review (PR #24); K8 fixture tests pending |
| EVAL-01 | Week 4 | ⬜ Pending |

**Coverage:**
- Active v1 requirements: **6**
- Mapped to phases: **6**
- Unmapped: **0** ✓

---

*Requirements defined: 2026-11-XX*
*Last updated: 2026-12-10 — MINING-01 complete (P2 + P6 FP-Growth comparison); MINING-02 in progress with only the P7 cache pending; REC-01 has K1–K8 implemented; EVAL-01 has K5–K8 implemented (K8 in review).*