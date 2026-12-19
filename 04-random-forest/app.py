from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

st.title("Term deposit regression")
st.write("Explore regression on a binary target. The notebook compares classifiers separately.")
data = pd.read_csv(Path(__file__).with_name("bank_1.csv"))
x = data.drop(columns=["deposit", "duration"])
y = data["deposit"].map({"yes": 1, "no": 0})
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=0)
x_train = pd.get_dummies(x_train, drop_first=True, dtype=int)
x_test = pd.get_dummies(x_test, drop_first=True, dtype=int).reindex(
    columns=x_train.columns, fill_value=0
)

choice = st.sidebar.selectbox("Regressor", ["Linear regression", "Decision tree", "Random forest"])
if choice == "Linear regression":
    model = LinearRegression()
else:
    params = {
        "max_depth": st.sidebar.number_input("Maximum depth", 1, 100, 4),
        "min_samples_split": st.sidebar.number_input("Minimum samples to split", 2, 1000, 2),
        "min_samples_leaf": st.sidebar.number_input("Minimum samples per leaf", 1, 100, 1),
        "random_state": 0,
    }
    if choice == "Decision tree":
        model = DecisionTreeRegressor(**params)
    else:
        trees = st.sidebar.number_input("Number of trees", 1, 1000, 100)
        model = RandomForestRegressor(n_estimators=trees, **params)

if st.sidebar.button("Train and evaluate"):
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    st.subheader(choice)
    left, right = st.columns(2)
    left.metric("RMSE", f"{root_mean_squared_error(y_test, predictions):.4f}")
    right.metric("R²", f"{r2_score(y_test, predictions):.4f}")
    st.caption("Scores are regression estimates on a 0/1 target and may fall outside that range.")
    st.dataframe(x_test.assign(estimate=predictions))

if st.sidebar.checkbox("Show training features"):
    st.dataframe(x_train)
if st.sidebar.checkbox("Show raw data"):
    st.dataframe(data)
