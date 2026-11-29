python
import streamlit as st

st.set_page_config(page_title="Retail Basket Intelligence", layout="wide")

st.title("Retail Basket Intelligence")
st.subheader("Time-Aware Market Basket Analysis & Explainable Cart Recommendations")

tabs = st.tabs(["Explore", "Rules", "Time Compare", "Recommend", "Evaluation"])

with tabs[0]:
    st.header("Explore")
    st.info("Top products, basket size distribution, sales over time — coming from cleaned data pipeline.")

with tabs[1]:
    st.header("Rules")
    st.info("Association rules with support, confidence, and lift metrics.")

with tabs[2]:
    st.header("Time Compare")
    st.info("Rule lifecycle labels: stable, emerging, fading, seasonal.")

with tabs[3]:
    st.header("Recommend")
    st.info("Cart recommendations with plain-language explanations.")

with tabs[4]:
    st.header("Evaluation")
    st.info("Hit-rate @ K vs most-popular baseline.")

st.sidebar.header("Mining Thresholds")
support = st.sidebar.slider("Min Support", 0.01, 0.5, 0.1)
confidence = st.sidebar.slider("Min Confidence", 0.01, 1.0, 0.5)
lift = st.sidebar.slider("Min Lift", 0.1, 10.0, 1.0)