from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.title("Employee attrition rate")
model_path = Path(__file__).with_name("attrition.joblib")
if not model_path.exists():
    st.info("Run attrition.ipynb in this folder to create the model, then refresh.")
    st.stop()

model = joblib.load(model_path)

st.caption("Regression exercise only. The forest performed worse than the holdout mean.")
left, right = st.columns(2)
with left:
    education = st.slider("Education level", 1, 5, 3)
    service = st.slider("Time of service", 0, 43, 10)
    promotion = st.slider("Time since promotion", 0, 4, 2)
    growth = st.slider("Growth rate", 20, 74, 47)
    level = st.slider("Post level", 1, 5, 3)
    travel = st.slider("Travel rate", 0, 2, 1)
with right:
    st.caption("Encoded fields from the dataset")
    var7 = st.slider("VAR7", 1, 5, 3)
    var6 = st.slider("VAR6", 5, 9, 7)
    var5 = st.slider("VAR5", 1, 5, 3)
    var1 = st.slider("VAR1", 1, 5, 3)
    var3 = st.number_input("VAR3", -2.7762, 1.8688, -0.4537, format="%.4f")

if st.button("Estimate attrition rate"):
    inputs = pd.DataFrame([{
        "VAR7": var7, "VAR6": var6, "VAR5": var5, "VAR1": var1, "VAR3": var3,
        "growth_rate": growth, "Time_of_service": service,
        "Time_since_promotion": promotion, "Travel_Rate": travel,
        "Post_Level": level, "Education_Level": education,
    }])
    st.metric("Estimated rate", f"{model.predict(inputs)[0]:.4f}")
