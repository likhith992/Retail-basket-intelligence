# Precomputed Rule Store (P7)

The Time Compare tab must not rerun Apriori every time Streamlit reruns a
widget. P7 stores one completed time-window analysis in
`data/precomputed_rules.json`; loading that file is a JSON read and validation,
not a mining operation.

## Store contents

The file is compact UTF-8 JSON with `schema_version: 1` and these top-level
keys:

| Key | Contents |
|-----|----------|
| `schema_version` | Store schema version; the loader rejects unknown versions. |
| `generated_at` | UTC timestamp for provenance. |
| `source` | Human-readable source label. |
| `algorithm` | `apriori` (the default) or `fpgrowth`. |
| `parameters` | Mining thresholds, stable ratio, date column. |
| `counts` | Window/rule counts and lifecycle distribution. |
| `windows` | The P3 window table, including excluded windows. |
| `rules_by_window` | Long per-window rules (`window` + the six static rule columns). |
| `matched_rules` | Cross-window presence, summary metrics and `lifecycle`. |

`rules_by_window` is the P4 output in long form. `matched_rules` is the P4
cross-window matrix after P5 lifecycle labelling. Both are stored so the UI can
show window-level details without recomputing either step.

The committed store was generated from the local UCI Online Retail dataset
after the normal cleaning pipeline, with 12 equal-length windows and the
default `min_support=0.025`. It contains 2,046 rule-window rows, 1,286 unique
rules, and 5 stable / 89 emerging / 57 fading / 1,135 seasonal labels.

## Loading in code

```python
from src.time_compare import (
    load_precomputed_rules,
    load_precomputed_store,
    precomputed_store_available,
)

if precomputed_store_available():
    store = load_precomputed_store()
    windows = store.windows
    per_window_rules = store.per_window_rules
    labelled_rules = store.matched_rules
    metadata = store.metadata
```

`load_precomputed_rules()` is a convenience wrapper that returns only
`matched_rules`. The loader checks the schema version, required keys, record
shapes, timestamps and lifecycle labels; it never calls `mine_window_rules()`
or `mine_rules()`.

For the app, `src.app.load_precomputed_rules_for_ui()` wraps the loader in
Streamlit's `@st.cache_data`, so the tab reads and validates the file once per
process:

```python
from src.app import load_precomputed_rules_for_ui, precomputed_rules_available

if precomputed_rules_available():
    store = load_precomputed_rules_for_ui()
    # S4 renders store.windows / store.matched_rules here.
```

The S4 Time Compare tab is still responsible for the table and lifecycle
visualisation. The P7 loader is the app-side cache boundary; it replaces live
mining in that tab.

## Regenerating the store

Regenerate the file only when the dataset, window policy or thresholds change:

```python
from src.cleaning import clean_data
from src.data_loading import load_file
from src.time_compare import make_time_windows, precompute_rules

raw = load_file("data/online_retail.csv")
cleaned, _ = clean_data(raw)
windows = make_time_windows(cleaned)

precompute_rules(
    cleaned,
    windows,
    min_support=0.025,
    source="UCI Online Retail (data/online_retail.csv)",
)
```

`precompute_rules()` writes the default path and returns the validated store.
Use `build_precomputed_store()` and `save_precomputed_store()` separately if
the JSON should be inspected before it is written.

## Limitations

- The store is a snapshot of one dataset and one set of thresholds. The app
  must not use it as if it had been mined with different sidebar values.
- The cache does not invalidate itself. Regenerate it when the data or
  parameters change; check `metadata["parameters"]` against the active UI
  settings in S4/S7.
- The store is a committed artifact (about 1 MB) and is deliberately not
  ignored by `.gitignore`, unlike the large UCI CSV.
- Rule metrics are stored at full precision; rounding remains a display
  concern.
