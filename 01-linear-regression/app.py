from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.title("Advertising sales estimate")
model_path = Path(__file__).with_name("sales.joblib")
if not model_path.exists():
    st.info("Run sales.ipynb in this folder to create the model, then refresh.")
    st.stop()

model, cutoff, median = joblib.load(model_path)

st.write("Set the three media budgets in the same units as Advertising.csv.")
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
