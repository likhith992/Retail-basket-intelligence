# Apriori vs FP-Growth (P6)

**Owner:** Pragathi M Prabhu (4JK24CS082)
**Status:** Implemented and measured — 2026-12-09
**Code:** `src/mining.py`, `src/time_compare.py`
**Requirement:** MINING-01 (`.planning/REQUIREMENTS.md`)
**Related:** `docs/rule_schema.md`, `src/time_compare.py` (P3–P5)

This document records the optional FP-Growth path and the measured runtime
comparison with Apriori. **Apriori remains the default.** FP-Growth is an
alternative frequent-itemset miner behind the same rule contract, not a change
to the six required rule columns, thresholds or ordering.

---

## 1. API

Use either form:

```python
from src.mining import mine_rules, mine_rules_fpgrowth

apriori_rules = mine_rules(matrix, min_support=0.02)
fpgrowth_rules = mine_rules_fpgrowth(matrix, min_support=0.02)

# Equivalent explicit form
fpgrowth_rules = mine_rules(
    matrix,
    min_support=0.02,
    algorithm="fpgrowth",
)
```

Per-window mining can use FP-Growth on the same windows and thresholds:

```python
from src.time_compare import mine_window_rules

fpgrowth_window_rules = mine_window_rules(
    cleaned,
    windows,
    min_support=0.025,
    min_confidence=0.5,
    min_lift=1.0,
    max_len=3,
    algorithm="fpgrowth",
)
```

Both paths run the same validation, use the same `association_rules()` call,
canonicalise both rule sides, generate the same stable `rule_id` values and
return the same sorted six-column DataFrame as Apriori. The only difference is
the frequent-itemset miner (`apriori()` vs `fpgrowth()`).

`algorithm` accepts exactly `"apriori"` or `"fpgrowth"`; anything else raises
`ValueError`. Omitting it preserves the pre-P6 Apriori behaviour.

---

## 2. Benchmark setup

Measured on the local UCI Online Retail dataset (`data/online_retail.csv`),
after the normal cleaning pipeline:

| Item | Value |
|---|---|
| Machine | 12th Gen Intel Core i5-1235U (10 cores / 12 logical), 16 GB RAM |
| OS | Windows 11 (10.0.26100) |
| Python | 3.13.17 |
| pandas | 3.1.2 |
| mlxtend | 0.25.0 |
| Static matrix | 19,944 invoices × 3,476 products |
| Static thresholds | `min_support=0.02`, `min_confidence=0.5`, `min_lift=1.0`, `max_len=3` |
| Windows | 12 equal windows, all included at `min_baskets=50` |
| Window matrices | 1,108–3,005 baskets, 1,364–2,257 products each |
| Window thresholds | `min_support=0.025`, other thresholds same |
| Product filter | `min_product_frequency=5` |

Method:

- Build the static matrix and all 12 window matrices **once**, before timing.
- Warm up each algorithm once, then run **5 timed rounds** per scenario.
- Alternate the algorithm order between rounds to reduce ordering bias.
- Time only mining calls with `time.perf_counter()`; matrix construction and
  per-window result assembly are excluded.
- Report the **median** across the 5 rounds and the observed range.
- Verify the resulting rule DataFrames are exactly equal, including rule order
  and metric values.

---

## 3. Results

| Scenario | Rules produced | Apriori median | FP-Growth median | FP-Growth / Apriori |
|---|---:|---:|---:|---:|
| Static full matrix | 62 | **0.805 s** | **1.783 s** | **2.22× slower** |
| 12 windows (total) | 2,046 rows / 1,286 unique | **0.837 s** | **2.205 s** | **2.63× slower** |

Observed ranges across the 5 rounds:

| Scenario | Apriori range | FP-Growth range |
|---|---|---|
| Static full matrix | 0.760–0.858 s | 1.630–1.831 s |
| 12 windows (total) | 0.803–0.916 s | 2.073–2.332 s |

Rule-set equality:

- Static: both algorithms returned the same 62 rules; the DataFrames and
  `rule_id` order were exactly equal.
- Windows: both returned the same 2,046 rule-window rows and 1,286 unique
  rules; the DataFrames and `rule_id` order were exactly equal.

---

## 4. Interpretation

In this environment and at these shallow itemset depths (`max_len=3`),
**mlxtend's Apriori implementation was faster than its FP-Growth
implementation** on both the static matrix and the windowed workload. The
FP-Growth path therefore remains optional and is not the default.

This is a measured observation, not a general claim that Apriori is always
faster:

- FP-Growth's tree construction and traversal overhead is not amortised here;
  `max_len=3` and the support thresholds keep the Apriori candidate search
  small.
- FP-Growth can be attractive on denser data, lower support thresholds or
  deeper itemsets, where candidate generation becomes expensive. Those cases
  were not benchmarked.
- The two implementations in mlxtend 0.25.0 can have different constant
  factors; another library or version may rank them differently.

The practical decision for this project is unchanged: Apriori is the default
for the UI and precomputed store, while FP-Growth is available for an optional
comparison without changing the rule schema.

---

## 5. Reproduction

Run the normal cleaning and matrix construction first, then compare:

```python
from src.mining import mine_rules

params = dict(
    min_support=0.02,
    min_confidence=0.5,
    min_lift=1.0,
    max_len=3,
)

apriori_rules = mine_rules(matrix, **params)
fpgrowth_rules = mine_rules(matrix, algorithm="fpgrowth", **params)

assert apriori_rules.equals(fpgrowth_rules)
```

For the windowed run, build each included window's matrix once and pass the
same matrix to both algorithms. Do not include matrix construction in the
mining timing; it is identical for both paths.

---

## 6. Caveats

- These are single-machine wall-clock timings. Background load, thermal
  throttling and filesystem caching can change absolute numbers; compare the
  relative direction and rerun on the target machine before making a runtime
  claim in the final report.
- No peak-memory measurement was taken. `apriori(..., low_memory=True)` is
  still used for the default path.
- FP-Growth was run with mlxtend's default single-job settings.
- The benchmark uses the same thresholds for both algorithms; it does not
  search for a configuration where FP-Growth wins.

---

## 7. P6 acceptance

- [x] FP-Growth runs through `mine_rules_fpgrowth()` and
      `mine_rules(..., algorithm="fpgrowth")`.
- [x] Per-window mining accepts `algorithm="fpgrowth"` on the same windows.
- [x] Both algorithms produce the same six-column rule contract and stable
      rule IDs.
- [x] Static and per-window runtime differences are measured and documented.
- [x] Apriori remains the default, so existing pipeline and UI behaviour is
      unchanged.
