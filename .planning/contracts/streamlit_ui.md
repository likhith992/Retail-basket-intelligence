# Streamlit UI Contract

**Owner:** S B Adhya (proposes), all approve

## Tabs
1. Explore — top products, basket size distribution, sales over time
2. Rules — rule table with support/confidence/lift
3. Time Compare — stable/emerging/fading/seasonal labels
4. Recommend — cart multiselect + explained suggestions
5. Evaluation — hit-rate @ K vs popularity baseline

## Sidebar
- File uploader (CSV/Excel)
- Column mapping controls
- Mining thresholds: support, confidence, lift sliders
- "Mine" button (lazy-load trigger)

## Caching
- `@st.cache_data` on data loading, cleaning, basket matrix, mining
- `@st.cache_resource` on expensive objects