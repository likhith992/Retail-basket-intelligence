# Rule Output Schema Contract

**Owner:** Pragathi (proposes), all approve

## Rule Fields
| Field | Type | Description |
|-------|------|-------------|
| rule_id | string | Unique identifier |
| antecedent | list[str] | Trigger items (StockCodes) |
| consequent | list[str] | Suggested items (StockCodes) |
| support | float | P(A ∩ B) |
| confidence | float | P(A ∩ B) / P(A) |
| lift | float | Confidence / P(B) |
| window | string | Time window label (for time-aware rules) |
| lifecycle | string | stable / emerging / fading / seasonal |

## Fixture (Tea→Biscuits)
- support = 0.10, confidence = 0.50, lift = 2.0