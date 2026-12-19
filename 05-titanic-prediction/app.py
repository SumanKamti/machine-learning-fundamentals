import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

root = str(Path(__file__).resolve().parents[1])
if root not in sys.path:
    sys.path.insert(0, root)
from portfolio_data import load_data


@st.cache_resource
def train_model():
    data = load_data("titanic")
    x = data[["pclass", "sex", "age", "fare", "embarked"]].copy()
    y = data["survived"].map({0: "Not Survived", 1: "Survived"})
    train, _, labels, _ = train_test_split(x, y, test_size=0.2, random_state=12)
    train = train.fillna({"age": train.age.median(), "embarked": train.embarked.mode().iloc[0]})
    train["sex"] = train.sex.map({"male": 0, "female": 1})
    train["embarked"] = train.embarked.map({"C": 0, "Q": 1, "S": 2})
    return RandomForestClassifier(random_state=12).fit(train, labels)


st.title("Titanic survival")
try:
    model = train_model()
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

st.caption("Random forest with five passenger features")
left, right = st.columns(2)
with left:
    pclass = st.selectbox("Passenger class", [1, 2, 3])
    sex = st.selectbox("Sex", ["Male", "Female"])
    age = st.slider("Age", 0.0, 80.0, 25.0, step=0.5)
with right:
    fare = st.number_input("Ticket fare", 0.0, 513.0, 50.0)
    port = st.selectbox("Port of embarkation", ["Southampton", "Cherbourg", "Queenstown"])

features = {
    "pclass": pclass,
    "sex": int(sex == "Female"),
    "age": age,
    "fare": fare,
    "embarked": {"Cherbourg": 0, "Queenstown": 1, "Southampton": 2}[port],
}

if st.button("Predict survival"):
    result = model.predict(pd.DataFrame([features]))[0]
    st.metric("Predicted outcome", result)
