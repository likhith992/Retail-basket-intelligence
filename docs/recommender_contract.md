# Recommender Contract (K1)

**Owner:** Khushi K Kantaria (4JK24CS056)
**Status:** K1 merged (PR #6); K2 merged (PR #10); K3 merged (PR #23); K4 merged (PR #24); K5 time-split holdout merged (PR #27); K6 hit-rate @ K merged (PR #30); K7 baseline comparison merged (PR #32); K8 fixture unit tests implemented on `feat/khushi` (PR pending review)
**Version:** 1.1 (2026-12-09) — clarifies fallback suggestion fields (§3.4)
**Code:** `src/recommender.py`
**Requirement:** REC-01 (`.planning/REQUIREMENTS.md`)
**Consumers:** Streamlit **Recommend** tab (S5) and evaluation (K5–K7)

This document fixes the input/output contract, the cart-matching rule, the
ranking rule, the explanation format and the cold-start fallback. Work
packages implemented the behaviour without changing this contract: **K2**
(matching and cart exclusion), **K3** (ranking and explanation text), **K4**
(popularity fallback). Any change to this contract is a team decision, not a
silent edit.

---

## 1. Scope

**In scope**

- The shape of a recommendation request and response.
- How a rule matches a cart.
- How duplicate products and duplicate rules are resolved.
- How suggestions are ordered and how many are returned.
- The exact plain-language explanation sentence.
- The cold-start fallback when no rule matches.

**Out of scope**

- Mining rules, thresholds, support/confidence/lift computation (P1–P6).
- Time-window filtering and lifecycle labels (P3–P5).
- Time-split evaluation and hit-rate@K (K5–K7).
- UI rendering, caching and layout (S5).

---

## 2. Input contract

```python
recommend(
    cart_items: Sequence[str],
    rules: Iterable[Mapping[str, Any]],
    k: int = 5,
    popularity: Mapping[str, float] | None = None,
) -> RecommendationResult
```

### 2.1 `cart_items`

| Property | Rule |
|---|---|
| Type | Sequence of strings (not a bare string) |
| Contents | StockCodes, e.g. `["85123A", "71053"]` |
| Duplicates | Allowed; removed in first-seen order |
| Empty cart | Allowed; takes the fallback path |
| Empty item | Rejected with `ValueError` |

Set semantics are used for matching: order and repetition do not matter.

### 2.2 `rules`

An iterable of rule mappings. Each mapping must contain the fields defined by
`.planning/contracts/rule_schema.md`:

| Field | Type | Required | Rule |
|---|---|---|---|
| `rule_id` | string | Yes | Non-empty; unique across the iterable |
| `antecedent` | sequence of strings | Yes | At least one non-empty StockCode |
| `consequent` | sequence of strings | Yes | At least one non-empty StockCode |
| `support` | number | Yes | Finite, `0 <= support <= 1` |
| `confidence` | number | Yes | Finite, `0 <= confidence <= 1` |
| `lift` | number | Yes | Finite, `lift >= 0` |
| `window` | string | No | Preserved, not interpreted in K1–K4 |
| `lifecycle` | string | No | Preserved, not interpreted in K1–K4 |

Extra fields are copied through unchanged. A pandas DataFrame is **not** an
iterable of rules; the caller passes `frame.to_dict("records")`.

Reference fixture (`rule_schema.md`): Tea → Biscuits with
`support = 0.10`, `confidence = 0.50`, `lift = 2.0`.

### 2.3 `k`

A positive integer. Default `5`. `k <= 0`, `True`/`False` and non-integers
raise `ValueError`.

### 2.4 `popularity`

Optional `StockCode -> non-negative score` mapping built **from the training
period only**. It is used only by the fallback. `None` means no fallback data.
Keys must be non-empty strings; scores must be finite and non-negative.

---

## 3. Output contract

```python
RecommendationResult = {
    "suggestions": list[Suggestion],
    "fallback_used": bool,
    "explanation_template": str,   # EXPLANATION_TEMPLATE
}
```

### 3.1 `Suggestion`

| Field | Type | Meaning |
|---|---|---|
| `product` | string | Suggested StockCode (never a cart item) |
| `rank` | integer | 1-based position in the returned list |
| `rule_id` | string | Rule that produced the suggestion |
| `antecedent` | list[str] | That rule's trigger items |
| `consequent` | list[str] | That rule's consequent items |
| `support` | float | Real rule metric |
| `confidence` | float | Real rule metric |
| `lift` | float | Real rule metric |
| `explanation` | string | Plain-language sentence built from the metrics |

`rank` is always `1..len(suggestions)`. A product appears at most once in
`suggestions`.

### 3.2 `fallback_used`

`True` when rule matching produced **zero** candidates and the popularity
fallback path was entered — even if the fallback then produced no suggestions
(for example, no popularity data). `False` when suggestions came from rules.

### 3.3 `explanation_template`

Always the exact string in `src/recommender.py`:

```text
Because {trigger_items} are in your cart, we suggest {consequent}. Support: {support:.3f}, Confidence: {confidence:.3f}, Lift: {lift:.2f}.
```

Formatting rules:

- `trigger_items` and `consequent` are joined with `", "`, with the final two
  items joined by `" and "` when there are more than two.
- `support` and `confidence` use three decimals; `lift` uses two.
- Values are the rule's real metrics. No invented numbers.

Example rendering for the Tea → Biscuits fixture:

```text
Because TEA are in your cart, we suggest BISCUITS. Support: 0.100, Confidence: 0.500, Lift: 2.00.
```

### 3.4 Fallback suggestion fields (K4)

The fallback is not rule-based, so its suggestions still use the `Suggestion`
shape but carry neutral placeholders instead of invented rule metrics:

| Field | Value |
|---|---|
| `product` | Popular StockCode (not in the cart) |
| `rank` | 1-based position after popularity ordering |
| `rule_id` | `""` |
| `antecedent` | `[]` |
| `consequent` | `[product]` |
| `support` / `confidence` / `lift` | `0.0` (placeholders, **not** measured rule metrics) |
| `explanation` | `"Popular item: {product}."` |

`fallback_used` is `True` for every fallback response, and
`explanation_template` remains the fixed rule template above.

---

## 4. Cart-matching and ranking algorithm

The algorithm below is the contract K2–K4 implement.

**Implementation status:** K2 implements steps 1–3 in `match_rules()`, which
returns raw `MatchCandidate` records. K3 implements steps 4–7 in
`rank_candidates()` and wires them into `recommend()` on the rule-match path
(duplicate resolution, ranking, truncation and explanations). K4 implements
step 8 (popularity fallback) inside `recommend()`; no recommender path now
raises `NotImplementedError`.

1. **Normalize the cart.** Validate items and remove duplicates in first-seen
   order. An empty cart is valid.
2. **Match rules.** A rule matches when every item in its `antecedent` is
   present in the cart. Antecedent order and duplicates are irrelevant (set
   inclusion). A rule with an antecedent larger than the cart never matches.
3. **Expand consequents.** Every product in a matching rule's `consequent`
   becomes a candidate **unless it is already in the cart**. A multi-item
   consequent therefore yields one candidate per new product.
4. **Resolve duplicates.** When several rules suggest the same product, keep
   exactly one rule — the best by `(lift desc, confidence desc, support desc,
   rule_id asc)`. This keeps the output deterministic.
5. **Rank candidates.** Sort by `lift desc`, `confidence desc`, `support desc`,
   `product asc`. Ties are therefore stable and reproducible.
6. **Truncate.** Keep the first `k` candidates and assign `rank = 1..n`.
7. **Explain.** Build each `explanation` from its selected rule's real
   metrics using the template in §3.3.
8. **Fallback.** If step 3 produced no candidate, set `fallback_used = True`
   and return up to `k` products from `popularity`, excluding cart items,
   ordered by `popularity desc`, then `product asc`. Each suggestion uses the
   neutral field values in §3.4. If `popularity` is `None` or has no eligible
   products, return an empty `suggestions` list (still with
   `fallback_used = True`).

### Why lift is the primary key

REC-01 allows ranking by lift **or** confidence. Lift is chosen because it
measures how much the consequent is associated with the antecedent beyond
chance, which is the property the UI explains. Confidence is the first
tie-break, then support, so the order is total and deterministic.

---

## 5. Errors

All contract violations raise `ValueError` with the offending field named.
Nothing is silently dropped or coerced.

| Situation | Result |
|---|---|
| Bare string passed as `cart_items` | `ValueError` |
| Empty / non-string cart item | `ValueError` |
| Rule is a single mapping, not an iterable of mappings | `ValueError` |
| Missing required rule field | `ValueError` with field name(s) |
| Empty `antecedent` or `consequent` | `ValueError` |
| Non-finite or negative metric | `ValueError` |
| `support` or `confidence` above 1 | `ValueError` |
| Duplicate `rule_id` | `ValueError` |
| `k <= 0` or `k` not an int | `ValueError` |
| Invalid popularity mapping/score | `ValueError` |

When `cart_items` and `rules` are valid but `k` is invalid, `recommend()`
still raises `ValueError` before any matching or fallback work, so callers get
the contract error first.

---

## 6. Examples

### 6.1 Rule-match path (K3)

```python
cart = ["TEA"]
rules = [
    {
        "rule_id": "R-TEA-BISCUIT",
        "antecedent": ["TEA"],
        "consequent": ["BISCUITS"],
        "support": 0.10,
        "confidence": 0.50,
        "lift": 2.0,
    }
]
```

Expected result:

```python
{
    "suggestions": [
        {
            "product": "BISCUITS",
            "rank": 1,
            "rule_id": "R-TEA-BISCUIT",
            "antecedent": ["TEA"],
            "consequent": ["BISCUITS"],
            "support": 0.10,
            "confidence": 0.50,
            "lift": 2.0,
            "explanation": (
                "Because TEA are in your cart, we suggest BISCUITS. "
                "Support: 0.100, Confidence: 0.500, Lift: 2.00."
            ),
        }
    ],
    "fallback_used": False,
    "explanation_template": EXPLANATION_TEMPLATE,
}
```

### 6.2 Cold-start path (K4)

A cart with no matching rule (or an empty cart) and
`popularity = {"MILK": 40, "BREAD": 35, "TEA": 20}` with `k = 2` returns:

```python
{
    "suggestions": [
        {
            "product": "MILK",
            "rank": 1,
            "rule_id": "",
            "antecedent": [],
            "consequent": ["MILK"],
            "support": 0.0,
            "confidence": 0.0,
            "lift": 0.0,
            "explanation": "Popular item: MILK.",
        },
        {
            "product": "BREAD",
            "rank": 2,
            "rule_id": "",
            "antecedent": [],
            "consequent": ["BREAD"],
            "support": 0.0,
            "confidence": 0.0,
            "lift": 0.0,
            "explanation": "Popular item: BREAD.",
        },
    ],
    "fallback_used": True,
    "explanation_template": EXPLANATION_TEMPLATE,
}
```

`TEA` is not suggested because it is in the cart. The fallback is
popularity-based, not rule-based, so the rule-specific fields are neutral
placeholders (§3.4). When `popularity` is `None` or has no eligible products,
`suggestions` is empty and `fallback_used` is still `True`.

---

## 7. Integration notes

- **Mining (Pragathi):** export rules with `frame.to_dict("records")`; then
  `recommend(cart, rules_df.to_dict("records"))` validates them. Do not pass
  the DataFrame itself.
- **K2 helper (Khushi):** `match_rules(cart, rules)` validates the same inputs
  and returns raw candidates (one per new consequent product per matching
  rule). It intentionally does not rank, explain, deduplicate across rules or
  fall back.
- **K3 helper (Khushi):** `rank_candidates(candidates, k)` resolves duplicate
  products (best rule by lift, confidence, support, rule_id), ranks by lift,
  confidence, support and product, truncates to `k`, and builds each
  explanation from the selected rule's real metrics. `recommend()` uses it on
  the rule-match path.
- **K4 fallback (Khushi):** `recommend()` enters the popularity fallback when
  no rule produces a candidate. It excludes cart items, orders by popularity
  desc then product asc, truncates to `k`, and returns the neutral fields in
  §3.4. `fallback_used` is `True` even when the fallback yields no
  suggestions.
- **Recommend tab (S5):** call `recommend` with the multiselect cart, the
  active rule set and the train popularity series. Render `product` and
  `explanation`; show a "popular items" note when `fallback_used` is true.
- **Evaluation (K5–K7):** call the same function with rules mined from the
  training period and popularity computed from the training period only.
  Hide one test item, recommend top-K and count a hit. No separate
  recommendation logic is allowed in evaluation.
- **Time-aware rules (P4–P6):** `window` and `lifecycle` are carried through
  untouched. K1–K4 do not filter on them; the UI or evaluation may filter
  the rule set before calling `recommend`.

---

## 8. Acceptance criteria (K1)

- [x] Input shape (cart, rules, `k`, popularity) is defined.
- [x] Output shape (`suggestions`, `fallback_used`, `explanation_template`)
      is defined and typed in `src/recommender.py`.
- [x] Cart-matching logic is specified exactly (full antecedent, set
      semantics, cart items excluded).
- [x] Ranking, duplicate resolution, top-K and tie-breaking are specified.
- [x] Explanation sentence and metric formatting are specified.
- [x] Cold-start fallback is specified.
- [x] Error behaviour is specified and enforced by validation functions.

### 8.1 Acceptance criteria (K2)

- [x] A rule matches only when every antecedent item is in the cart (set
      semantics; order and duplicate cart items do not matter).
- [x] Consequent products already in the cart are excluded.
- [x] A multi-item consequent expands to one candidate per new product.
- [x] Repeated consequent items within a rule are collapsed.
- [x] `match_rules()` validates carts and rules with the K1 helpers.
- [x] Tests cover full-antecedent matching, cart exclusion, empty inputs and
      hand-off from P2 mined rule records.

### 8.2 Acceptance criteria (K3)

- [x] Duplicate products are resolved to one rule by
      `(lift desc, confidence desc, support desc, rule_id asc)`.
- [x] Candidates are ranked by `lift desc`, `confidence desc`, `support desc`
      and `product asc`.
- [x] Results are truncated to `k` and `rank` is assigned `1..n`.
- [x] Each explanation is built from the selected rule's real
      support/confidence/lift using `EXPLANATION_TEMPLATE`.
- [x] Item lists follow §3.3 joining: one item as-is, two with `", "`, and
      three or more with `", "` plus `" and "` before the final item.
- [x] `rank_candidates()` validates `k` and candidate records, and does not
      mutate its input.
- [x] Tests cover the fixture result, every ranking key, duplicate resolution,
      truncation, explanation formatting and P2 mined-rule hand-off.

### 8.3 Acceptance criteria (K4)

- [x] The fallback triggers only when rule matching produces zero candidates.
- [x] Products already in the cart are excluded from fallback suggestions.
- [x] Eligible products are ordered by `popularity desc`, then `product asc`.
- [x] Results are truncated to `k` and `rank` is assigned `1..n`.
- [x] `fallback_used` is `True` even when no popularity data or eligible
      product yields an empty `suggestions` list.
- [x] Fallback suggestions use the neutral placeholders in §3.4 and the
      `"Popular item: <product>."` explanation.
- [x] `popularity` is validated and never mutated.
- [x] Tests cover trigger conditions, ordering, cart exclusion, truncation,
      empty fallback data, neutral fields and rule-path precedence.

K1's test suite verifies the contract surface and validation. K2 implements
contract steps 1–3 in `match_rules()`. K3 implements steps 4–7 in
`rank_candidates()` and `recommend()`. K4 implements step 8 (popularity
fallback) inside `recommend()`.

---

## 9. Change control

This contract is part of the shared interface between Khushi (recommender),
Pragathi (rules), S B Adhya (UI) and the evaluation work. Changes require a
team decision and a follow-up PR that updates this document, `src/recommender.py`,
the tests and every consumer. Do not change the output keys or the
explanation wording inside an unrelated PR.
