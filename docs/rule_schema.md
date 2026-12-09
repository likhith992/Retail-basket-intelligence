# Rule Output Schema (P1)

**Owner:** Pragathi M Prabhu (4JK24CS082)
**Status:** Proposed — P1–P2 complete; P6 adds optional FP-Growth without changing this schema
**Version:** 1.0 (2026-12-08)
**Code:** `src/mining.py`
**Requirement:** MINING-01 (`.planning/REQUIREMENTS.md`)
**Consumers:** Rules tab (S3), time-aware comparison (P3–P5), recommender
(K2–K4), evaluation (K5–K7)

This document fixes the shape of a mined rule, how a rule is identified, the
mining defaults and the mlxtend API surface used to produce the rules. P1
defines the contract and the shared helpers; **P2** implements the static
Apriori run behind `mine_rules()`. Any change to this contract is a team
decision, not a silent edit.

---

## 1. Scope

**In scope**

- The DataFrame and record shape of a rule.
- The stable rule ID and its canonical text.
- Canonical ordering of items and of the rule list.
- Metric definitions (`support`, `confidence`, `lift`).
- Mining parameters, defaults and validation.
- Empty-result and error behaviour.
- The mlxtend calls P2 will use, and the version caveats.

**Out of scope**

- Per-window mining, lifecycle labels (P3–P5).
- FP-Growth benchmark methodology (P6; see `docs/fp_growth_comparison.md`).
- Cart matching, ranking and explanations (K2–K3).
- UI layout and formatting (S3).

---

## 2. DataFrame schema

`mine_rules()` returns a `pandas.DataFrame` with exactly these columns, in
this order:

| Column | dtype | Constraint | Meaning |
|---|---|---|---|
| `rule_id` | `object` (str) | `^R-[0-9a-f]{12}$`, unique per rule set | Stable rule identity |
| `antecedent` | `object` (list[str]) | ≥ 1 item, sorted, unique | Trigger StockCodes |
| `consequent` | `object` (list[str]) | ≥ 1 item, sorted, unique | Suggested StockCodes |
| `support` | `float64` | `0 ≤ support ≤ 1` | P(antecedent ∪ consequent) |
| `confidence` | `float64` | `0 ≤ confidence ≤ 1` | P(consequent \| antecedent) |
| `lift` | `float64` | `lift ≥ 0` | confidence / P(consequent) |

Later work packages may **append** `window` (P4) and `lifecycle` (P5). They
must not remove, rename or reorder the six columns above. Consumers must
therefore select by name, not by position.

One row is one rule. When several rules share the same consequent, each keeps
its own row; the recommender resolves duplicates later (K2–K4).

Metrics are stored at full precision. Rounding is a display concern only
(`support`/`confidence` to 3 decimals, `lift` to 2, matching
`docs/recommender_contract.md`).

---

## 3. Record schema

`rules_to_records(rules)` converts the DataFrame to the record form the
recommender already validates:

```python
RuleRecord = {
    "rule_id": str,
    "antecedent": list[str],
    "consequent": list[str],
    "support": float,
    "confidence": float,
    "lift": float,
}
```

`window` and `lifecycle`, when present, are copied through untouched, exactly
as required by `docs/recommender_contract.md` §2.2. The helper
re-canonicalizes both sides, so raw mlxtend `frozenset` values are converted
to sorted `list[str]`. A pandas DataFrame is **not** an iterable of rules;
consumers call `rules_to_records()` (or `frame.to_dict("records")` on a frame
that is already canonical).

---

## 4. Rule identity

The rule ID is computed by `make_rule_id()`:

```text
payload = "\x1f".join(sorted(antecedent)) + "=>" + "\x1f".join(sorted(consequent))
rule_id = "R-" + sha1(payload).hexdigest()[:12]
```

Properties that later packages depend on:

| Property | Why it matters |
|---|---|
| **Stable** | Same rule text always yields the same ID, across runs and time windows. P4 matches rules across windows by ID instead of row order. |
| **Direction-sensitive** | `A → B` and `B → A` are different rules and get different IDs. |
| **Order-insensitive inside a side** | `{A, B} → {C}` and `{B, A} → {C}` are the same rule and share one ID. |
| **Deterministic** | No randomness, timestamps or row counters in the ID, so precomputed stores (P7) stay reproducible. |

Example: `TEA → BISCUITS` → `R-e09743758a61`.

A 12-hex-character SHA-1 prefix gives 48 bits. The rule count per window is
in the thousands, so collisions are negligible; if two rules ever produced the
same ID, the miner drops the duplicate deterministically (same ID means same
canonical rule text).

---

## 5. Canonical ordering

- **Within a side:** items are de-duplicated and sorted ascending. mlxtend
  returns `frozenset`s, whose iteration order is not stable, so sorting is
  required for reproducible IDs and output.
- **Across rules:** the frame is sorted by `lift` desc, `confidence` desc,
  `support` desc, `rule_id` asc. This matches the recommender's tie-break
  order, so the UI table and the recommendation ranking agree.

---

## 6. Metric definitions

For a rule `A → C` over `N` baskets:

| Metric | Formula | Range |
|---|---|---|
| `support` | `count(A ∪ C) / N` | `[0, 1]` |
| `confidence` | `support(A ∪ C) / support(A)` | `[0, 1]` |
| `lift` | `confidence / support(C)` | `[0, ∞)` |

- `support(A) > 0` for any mined rule, because A must be frequent.
- `lift = 1` means independence; `> 1` means the items co-occur more than
  chance; `< 1` means less than chance.
- A lift cut-off of `1.0` is the default because rules below independence are
  not useful suggestions, but the parameter allows `0` for exploration.

---

## 7. Mining parameters

| Parameter | Default | Validation |
|---|---|---|
| `min_support` | `0.02` | finite, `0 < x ≤ 1` |
| `min_confidence` | `0.5` | finite, `0 < x ≤ 1` |
| `min_lift` | `1.0` | finite, `x ≥ 0` |
| `max_len` | `3` | `None` or integer `≥ 2` |

`max_len ≥ 2` because a rule needs at least one item on each side.

**Why these defaults.** The cleaned UCI matrix is 19,944 invoices × 3,476
products. Confidence and lift thresholds prune *rules*, not *itemsets* — the
expensive part is frequent-itemset generation, which is governed almost
entirely by `min_support`. At `min_support = 0.01` an itemset needs only ~199
baskets, and the candidate count can exhaust 8 GB. `0.02` (~399 baskets) plus
`max_len = 3` keeps the run bounded. These are defaults, not claims about the
best thresholds; the UI exposes support/confidence and the P8 report records
the measured result.

Filtering order: itemset miner (`apriori` or `fpgrowth`) with `min_support`
→ `association_rules(min_confidence)` → post-filter `lift ≥ min_lift`.

---

## 8. Empty results and errors

- **No rules:** return `empty_rules_frame()` — zero rows, the six contract
  columns and their dtypes. Never return `None` and never raise for an empty
  result. This includes a non-empty matrix whose itemsets do not produce any
  rule, and an empty basket matrix.
- **Invalid input:** raise `ValueError` naming the offending field
  (`min_support must be greater than 0 and at most 1`, etc.). Do not silently
  clamp or default.
- **P1 stub:** `mine_rules()` validates its arguments and then raises
  `NotImplementedError`; P2 replaces that raise with the Apriori
  implementation. The recommender's K1 contract uses the same
  contract-then-implement pattern.

---

## 9. Reference fixture: Tea → Biscuits

The acceptance fixture from MINING-01 and `.planning/contracts/rule_schema.md`.
Twenty baskets:

| Baskets | Contents |
|---|---|
| 1–2 | `TEA`, `BISCUITS` |
| 3–4 | `TEA` |
| 5–7 | `BISCUITS` |
| 8–20 | one unique filler product each |

Counts: `TEA` in 4/20, `BISCUITS` in 5/20, both in 2/20.

| Metric | Computation | Value |
|---|---|---|
| `support` | 2 / 20 | **0.10** |
| `confidence` | 0.10 / (4 / 20) | **0.50** |
| `lift` | 0.50 / (5 / 20) | **2.00** |

With `min_support = 0.10`, `min_confidence = 0.50`, `min_lift = 1.0`,
`max_len = 3`, exactly one rule survives:

```python
{
    "rule_id": "R-e09743758a61",
    "antecedent": ["TEA"],
    "consequent": ["BISCUITS"],
    "support": 0.10,
    "confidence": 0.50,
    "lift": 2.00,
}
```

The reverse rule `BISCUITS → TEA` has confidence `0.10 / 0.25 = 0.40`, so it
is filtered out. Fillers appear once (support 0.05) and never form a rule.
P2's `tests/test_mining.py` asserts these exact values.

---

## 10. mlxtend API study (P1)

Verified against **mlxtend 0.25.0**, the version installed by
`requirements.txt` (`mlxtend>=0.22.0`).

### 10.1 Input

`apriori()` takes a Boolean or 0/1 DataFrame: one row per transaction, one
column per item. L4's `build_basket_matrix()` already produces exactly that,
with `InvoiceNo` as the index and `StockCode` as columns. The index is ignored
by mlxtend; column names become the items. `TransactionEncoder` is therefore
**not** needed — converting the matrix back to transaction lists would only
waste memory.

### 10.2 `apriori`

```python
apriori(df, min_support=0.5, use_colnames=False, max_len=None,
        verbose=0, low_memory=False, n_jobs=1)
```

| Argument | Use in this project |
|---|---|
| `min_support` | Fraction of rows containing the itemset; the main cost/memory control. |
| `use_colnames=True` | Keep StockCodes as items instead of integer column indices. |
| `max_len` | Cap itemset length (default 3). |
| `low_memory=True` | Slower but smaller peak memory; worth it on 8 GB laptops. |
| `n_jobs` | Optional parallelism; left at `1` for deterministic, predictable runtime. |

Returned columns: `support` (`float64`) and `itemsets`
(`frozenset`). Example: `frozenset({"TEA", "BISCUITS"})`.

### 10.3 `association_rules`

```python
association_rules(df, metric="confidence", min_threshold=0.5)
```

| Argument | Use in this project |
|---|---|
| `df` | Frequent-itemset frame from `apriori` (`support`, `itemsets`). |
| `metric` | `"confidence"`; P2 then applies the `min_lift` cut-off itself. |
| `min_threshold` | Becomes `min_confidence`. |

Returned rule columns include `antecedents`, `consequents`, `antecedent
support`, `consequent support`, `support`, `confidence`, `lift`, `leverage`,
`conviction` and `zhangs_metric`. Only the first six are needed; the rest are
ignored.

**Version caveat.** The signature changed across the supported range:
0.22–0.23.1 have no `num_itemsets`, while 0.25 adds `num_itemsets`, `df_orig`,
`null_values` and `return_metrics`. P2 therefore passes **only** `df`,
`metric` and `min_threshold` — the arguments present and stable in every
version — and never passes `num_itemsets`. `support`, `confidence` and `lift`
are computed directly from the frequent-itemset supports and do not need it.
If the team later pins an exact mlxtend version, update this section and the
requirement line together.

### 10.4 Mapping to the contract

| mlxtend output | Contract output |
|---|---|
| `antecedents` (frozenset) | `antecedent` (sorted `list[str]`) |
| `consequents` (frozenset) | `consequent` (sorted `list[str]`) |
| `support`, `confidence`, `lift` | same names, `float64`, full precision |
| — | `rule_id` from `make_rule_id()` |

### 10.5 FP-Growth (added in P6)

`fpgrowth()` has the same input and output shape as `apriori()` for the
columns used here, so P6 swaps the miner without changing this schema. Use
`mine_rules(..., algorithm="fpgrowth")` or the convenience wrapper
`mine_rules_fpgrowth()`; `mine_window_rules(..., algorithm="fpgrowth")` does
the same per window. Apriori remains the default. P6 measured both algorithms
and recorded the runtime comparison in `docs/fp_growth_comparison.md`.

---

## 11. Integration notes

- **Rules tab (S3):** read the DataFrame directly; display `rule_id`,
  `antecedent`, `consequent`, `support`, `confidence`, `lift` with the
  formatting above. Do not recompute metrics in the UI.
- **Recommender (K2–K4):** `recommend(cart, rules_to_records(rules))`. The
  record helper guarantees `list[str]` sides and preserves `window` /
  `lifecycle` for later filtering.
- **Time-aware mining (P4–P5):** mine each window with the same parameters,
  keep `rule_id` unchanged for matching, and append `window` / `lifecycle`
  columns. The six static columns stay in place.
- **Evaluation (K5–K7):** filter the rule frame to the training window *before*
  converting to records; never mine on test-period data.
- **Precomputed store (P7):** `data/precomputed_rules.json` holds the window
  table, long per-window rules and matched/labelled rules plus the thresholds
  used. Load it with `src.time_compare.load_precomputed_store()` or the cached
  app wrapper `src.app.load_precomputed_rules_for_ui()`; see
  `docs/precomputed_store.md`. Rule IDs keep the store diffable and stable.

---

## 12. Acceptance checklist (P1)

- [x] Rule DataFrame schema documented with column types and constraints.
- [x] Record schema matches `docs/recommender_contract.md` and Khushi's
      `REQUIRED_RULE_FIELDS`.
- [x] Rule ID algorithm defined, stable and direction-sensitive.
- [x] Canonical ordering fixed for items and for the rule list.
- [x] `support` / `confidence` / `lift` definitions and ranges documented.
- [x] Defaults, validation ranges and filtering order documented.
- [x] Empty-result and error behaviour documented.
- [x] Tea → Biscuits fixture reproduced exactly (0.10 / 0.50 / 2.00).
- [x] mlxtend API surface studied and version caveats recorded.
- [x] Shared helpers implemented in `src/mining.py`: `canonicalize_itemset`,
      `make_rule_id`, `empty_rules_frame`, `validate_thresholds`,
      `rules_to_records`; `mine_rules` implementation in place.

P2 is implemented in `mine_rules()` and covered by `tests/test_mining.py`
(23 P2 tests, including the fixture above). P6 adds optional FP-Growth tests
in the same file and the runtime comparison in
`docs/fp_growth_comparison.md`. P3–P8 build on this contract.

---

## 13. Change control

This contract is shared by Pragathi (rules), Khushi (recommender and
evaluation) and S B Adhya (Rules tab). Changes require a team decision and a
follow-up PR that updates this document, `src/mining.py`, the tests and every
consumer. Do not change the column names, the rule ID algorithm or the metric
semantics inside an unrelated PR.
