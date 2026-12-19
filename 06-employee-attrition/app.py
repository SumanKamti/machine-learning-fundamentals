import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

root = str(Path(__file__).resolve().parents[1])
if root not in sys.path:
    sys.path.insert(0, root)
from portfolio_data import load_data, EMPLOYEE_FEATURES


@st.cache_resource
def train_model():
    data = load_data("employee")
    train, _, labels, _ = train_test_split(
        data[EMPLOYEE_FEATURES], data.Attrition_rate, test_size=0.2, random_state=52
    )
    forest = RandomForestRegressor(min_samples_leaf=2, min_samples_split=5, random_state=52)
    return forest.fit(train.fillna(train.mean()), labels)


st.title("Employee attrition rate")
try:
    model = train_model()
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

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
