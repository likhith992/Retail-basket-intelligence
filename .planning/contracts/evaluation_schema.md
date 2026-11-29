# Evaluation Output Schema Contract

**Owner:** Khushi (proposes), all approve

## Fields
| Field | Type | Description |
|-------|------|-------------|
| train_period | string | Earlier date range |
| test_period | string | Later date range (holdout) |
| hit_rate_at_k | float | Hit rate @ K |
| baseline_hit_rate_at_k | float | Most-popular baseline @ K |
| k | integer | Number of recommendations |