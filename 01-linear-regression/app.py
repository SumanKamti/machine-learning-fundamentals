import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

root = str(Path(__file__).resolve().parents[1])
if root not in sys.path:
    sys.path.insert(0, root)
from portfolio_data import load_data


@st.cache_resource
def train_model():
    data = load_data("sales")
    x = data[["tv", "radio", "newspaper"]]
    train, _, labels, _ = train_test_split(x, data.sales, test_size=0.2, random_state=123)
    cutoff = train.newspaper.quantile(0.99)
    median = train.newspaper.median()
    train.loc[train.newspaper > cutoff, "newspaper"] = median
    return LinearRegression().fit(train, labels), cutoff, median


st.title("Advertising sales estimate")
try:
    model, cutoff, median = train_model()
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

st.write("Set the three media budgets in the same units as the advertising dataset.")
tv = st.slider("TV", 0.7, 296.4, 149.8)
radio = st.slider("Radio", 0.0, 49.6, 22.9)
newspaper = st.slider("Newspaper", 0.3, 114.0, 25.8)

if st.button("Estimate sales"):
    # Apply the same training-set rule used in sales.ipynb.
    if newspaper > cutoff:
        newspaper = median
        st.caption("The model replaces extreme newspaper budgets with the training median.")
    inputs = pd.DataFrame([{"tv": tv, "radio": radio, "newspaper": newspaper}])
    st.metric("Estimated sales", f"{model.predict(inputs)[0]:.2f}")
