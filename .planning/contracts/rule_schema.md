# Rule Output Schema Contract

**Owner:** Pragathi (proposes), all approve
**Full contract:** [`docs/rule_schema.md`](../../docs/rule_schema.md)
**Code:** `src/mining.py`
**Status:** ✅ P1 complete on `feat/pragathi` — awaiting team approval (PR pending)

## Rule Fields
| Field | Type | Constraint | Description |
|-------|------|------------|-------------|
| rule_id | string | `^R-[0-9a-f]{12}$`, unique | Stable hash of the canonical rule text |
| antecedent | list[str] | ≥ 1 item, sorted | Trigger items (StockCodes) |
| consequent | list[str] | ≥ 1 item, sorted | Suggested items (StockCodes) |
| support | float | 0 ≤ x ≤ 1 | P(A ∩ B) |
| confidence | float | 0 ≤ x ≤ 1 | P(A ∩ B) / P(A) |
| lift | float | x ≥ 0 | Confidence / P(B) |
| window | string | optional | Time window label (added in P4) |
| lifecycle | string | optional | stable / emerging / fading / seasonal (added in P5) |

Static rules from P2 contain exactly the first six columns. Later packages may
append `window` and `lifecycle` without renaming or reordering them. Metrics
are stored at full precision and rounded only for display.

## Fixture (Tea→Biscuits)
- support = 0.10, confidence = 0.50, lift = 2.0
- rule_id = `R-e09743758a61`
- 20 baskets: TEA in 4, BISCUITS in 5, both in 2

See `docs/rule_schema.md` for the metric formulas, mining defaults, rule ID
algorithm, mlxtend API notes and acceptance checklist.
