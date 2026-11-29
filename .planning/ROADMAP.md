# Roadmap: Retail Basket Intelligence

**Timeline:** 6 weeks  
**Team:** 4 members  
**Delivery:** Live demo + written report + slides

## Week 1 — Foundation & Data Contract

**Goal:** Repo setup, environment, UCI inspection, column mapping UI shell.

- L1: Repo init, `requirements.txt`, UCI download, column inspection
- L2: Column-mapping schema definition
- P1: mlxtend API study, rule schema design
- K1: Recommender contract design
- S1: Streamlit scaffold, file uploader shell, sidebar thresholds

**Deliverable:** Working uploader + mapping UI; repo with starter files; UCI data inspected.

---

## Week 2 — Cleaning & Static Rule Mining

**Goal:** Cleaning pipeline + first Apriori rules on UCI data.

- L3, L4: Cleaning pipeline, StockCode lookup
- L5: Basket matrix with rare-product filtering
- P2: Static Apriori, support/confidence/lift, Tea→Biscuits fixture test
- K2: Antecedent matching implementation
- S2: Explore tab UI (top products, basket size, sales over time)
- S3: Rules tab UI

**Deliverable:** Cleaned UCI data; static rules output; validation fixture tests passing.

---

## Week 3 — Time-Aware Comparison

**Goal:** Temporal rule tracking (stable/emerging/fading/seasonal).

- L6: Basket matrix integration
- P3, P4: Date windows, per-window Apriori, cross-window matching
- P5: Rule lifecycle labels
- K3: Rank candidates, generate explanation sentences
- S4: Time Compare tab UI

**Deliverable:** Time-compare tab with rule lifecycle labels; precomputed rule store cached per window.

---

## Week 4 — Recommender & Evaluation

**Goal:** Cart recommendations with explanations + hit-rate evaluation.

- L7: End-to-end pipeline integration
- P6: FP-Growth optional comparison
- K4: Popularity fallback for cold-start
- K5, K6, K7: Time-split holdout, hit-rate @ K, baseline comparison
- S5: Recommend tab UI
- S6: Evaluation tab UI

**Deliverable:** Recommend tab + Evaluation tab working; hit-rate vs baseline results.

---

## Week 5 — Integration & Performance

**Goal:** Connect all tabs; caching; performance tuning.

- L8: Data quality report, end-to-end smoke test
- P8: Time-window report
- K8: Recommender unit tests
- S7: Connect all 5 tabs, caching, lazy-load
- S8: Dashboard polish, `session_state`

**Deliverable:** Full working dashboard; performance acceptable on UCI subset.

---

## Week 6 — Testing, Report, Demo Rehearsal

**Goal:** Polish, honest reporting, presentation readiness.

- S9: Report and PPT slides finalized
- S10: Honesty rule applied, demo rehearsed

**Deliverable:** Working demo, written report, slide deck, rehearsed presentation.

---

## MVP Definition (Minimum Viable Demo)

If time runs short, the demo must do at minimum:
1. Upload a retail CSV/Excel + map columns
2. Clean and show before/after row counts
3. Mine static association rules (support/confidence/lift) on cleaned data
4. Show one cart recommendation with a plain-language reason

Time-aware comparison and hit-rate evaluation can be presented as "designed" with precomputed mock visuals if not fully wired.

---

## Honesty Rule

Only demo what is actually built. Mark unfinished items as "designed / will build." Never quote results not produced.