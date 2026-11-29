# Recommender Output Schema Contract

**Owner:** Khushi (proposes), all approve

## Input
- cart_items: list[str] of StockCodes in user's cart

## Output
| Field | Type | Description |
|-------|------|-------------|
| suggestions | list[dict] | Ranked suggestions with explanation |
| fallback_used | boolean | Whether popularity fallback was triggered |
| explanation_template | string | Format for plain-language explanation |

## Explanation Format
"Because {trigger_items} are in your cart, we suggest {consequent}. Support: {support}, Confidence: {confidence}, Lift: {lift}."