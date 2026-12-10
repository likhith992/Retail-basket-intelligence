# Time-Window Rule Comparison Report (P8)

Lifecycle distribution of association rules across equal-length time windows,
computed from the bundled P7 precomputed rule store
(`data/precomputed_rules.json`).

- **Owner:** Pragathi M Prabhu (4JK24CS082)
- **Depends on:** P7 (precomputed store) — merged via PR #31
- **Scripts:** `src/time_compare.py` (`label_rule_lifecycles`, `load_precomputed_store`)
- **Verification:** `tests/test_rule_labels.py`

## 1. Purpose

This report documents how frequently each association rule appears across the
time windows and summarises the resulting lifecycle mix. It answers three
questions:

1. How many rules are **persistent** (present in almost every window)?
2. How many rules **appear** or **disappear** over the observed period?
3. How many rules are **window-specific or irregular**?

The report is generated offline from the P7 cache, so it requires no mining
run and no UCI download at read time.

## 2. Data and parameters

| Item | Value |
|------|-------|
| Source | UCI Online Retail (`data/online_retail.csv`) |
| Windows | 12 equal-length windows spanning 2010-12-01 → 2011-12-09 |
| Algorithm | Apriori (FP-Growth is the optional comparison, PR #19) |
| `min_support` (per window) | 0.025 |
| `min_confidence` | 0.5 |
| `min_lift` | 1.0 |
| `max_len` | 3 |
| `min_product_frequency` | 5 |
| `stable_ratio` | 0.75 |
| Per-window rule-window rows | 2,046 |
| Unique matched rules | 1,286 |

All 12 windows met the minimum basket threshold and were **included** in
labelling (no window was excluded).

## 3. Lifecycle definitions

Lifecycle is decided from rule **presence**, not from metric magnitude:

| Label | Rule |
|-------|------|
| `stable` | Present in at least `ceil(n_windows × 0.75)` windows **and** present in both the first and the last window. |
| `emerging` | Not stable, absent in the first window and present in the last. |
| `fading` | Not stable, present in the first window and absent in the last. |
| `seasonal` | Everything else: middle-only, intermittent, or single-window rules. Means "window-specific or irregular", not necessarily an annual season. |

With fewer than two included windows, every rule is labelled `seasonal`
because persistence cannot be measured.

## 4. Lifecycle distribution

| Lifecycle | Rules | Share of 1,286 | Interpretation |
|-----------|------:|---------------:|----------------|
| `stable` | 5 | 0.39% | Core rules present through the whole period |
| `emerging` | 89 | 6.92% | Absent early, present near the end |
| `fading` | 57 | 4.43% | Present early, gone by the end |
| `seasonal` | 1,135 | 88.26% | Window-specific or irregular |
| **Total** | **1,286** | **100.00%** | |

The heavy `seasonal` share is expected: most product pairs are intermittent at
a 0.025 per-window support floor, and only a very small set of tightly coupled
product pairs persists across all 12 months.

## 5. Per-window rule presence

Number of matched rules present in each window:

| Window | Start | End | Baskets | Rules present |
|--------|-------|-----|--------:|--------------:|
| W01 | 2010-12-01 | 2011-01-01 | 1,559 | 77 |
| W02 | 2011-01-01 | 2011-02-01 | 1,122 | 309 |
| W03 | 2011-02-01 | 2011-03-04 | 1,265 | 88 |
| W04 | 2011-03-04 | 2011-04-04 | 1,407 | 98 |
| W05 | 2011-04-04 | 2011-05-05 | 1,330 | 81 |
| W06 | 2011-05-05 | 2011-06-05 | 1,648 | 242 |
| W07 | 2011-06-05 | 2011-07-07 | 1,597 | 178 |
| W08 | 2011-07-07 | 2011-08-07 | 1,491 | 226 |
| W09 | 2011-08-07 | 2011-09-07 | 1,408 | 478 |
| W10 | 2011-09-07 | 2011-10-08 | 1,995 | 93 |
| W11 | 2011-10-08 | 2011-11-08 | 2,121 | 67 |
| W12 | 2011-11-08 | 2011-12-09 | 3,017 | 109 |

The peaks around W02, W06 and especially W09 reflect months where the same
product pairs crossed the support floor many times; the troughs are months
where those pairs were just below threshold.

## 6. Stable rules

Only five rules persist in all 12 windows:

| Rule ID | Antecedent | Consequent | Windows present | Mean lift |
|---------|-----------|-----------|----------------:|----------:|
| R-d8b51f341550 | 22699 | 22697 | 12 | 14.07 |
| R-f01c75d385d9 | 22697 | 22699 | 12 | 14.07 |
| R-94942125b431 | 22386 | 85099B | 12 | 6.43 |
| R-5427954194dc | 22727 | 22726 | 9 | 12.18 |
| R-70831e7f48c5 | 22726 | 22727 | 9 | 12.18 |

Stock codes 22697/22699 and 22726/22727 are familiar paired product sets that
co-occur across nearly every basket, so their reciprocal rules are stable by
construction. `22386 → 85099B` is a persistent cross-category pair.

## 7. Reproducing this report

```python
from src.time_compare import load_precomputed_store

store = load_precomputed_store()
matched = store.matched_rules

print(matched["lifecycle"].value_counts().reindex(
    ["stable", "emerging", "fading", "seasonal"], fill_value=0
))
```

To rebuild the store itself from raw transactions:

```python
from src.time_compare import precompute_rules, make_time_windows

windows = make_time_windows(transactions)          # 12 windows by default
store = precompute_rules(transactions, windows)     # writes data/precomputed_rules.json
```

## 8. Notes and limitations

- Lifetimes are relative to the 12 windows in this store; changing
  `n_windows`, `stable_ratio`, or the support floor changes the labels.
- Presence is derived from the per-window mined rule set, so a rule that is
  just below the support floor in a window counts as absent there.
- `seasonal` is a catch-all: a rule appearing only in a single window and a
  rule appearing every other window both fall into it. The per-window table
  in §5 is the place to distinguish them.
- The report is descriptive. It does not claim causality for emerging or
  fading rules.
