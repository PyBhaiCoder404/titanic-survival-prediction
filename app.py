"""A small Streamlit form for trying the saved Titanic survival model."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "titanic_survival_model.joblib"


st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")
st.title("Titanic Survival Predictor")
st.write(
    "Enter a few passenger details to see the model's estimate. "
    "This is a classroom prediction exercise, not a claim about what would "
    "certainly have happened to an individual passenger."
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "The model file is missing. Run `python train_model.py` first."
        )
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as error:
    st.error(str(error))
    st.stop()


with st.form("passenger_details"):
    st.subheader("Passenger details")

    col1, col2 = st.columns(2)
    with col1:
        passenger_class = st.selectbox(
            "Passenger class", options=[1, 2, 3], index=2,
            help="1 = first class, 2 = second class, 3 = third class.",
        )
        sex = st.selectbox("Sex", options=["female", "male"])
        age = st.number_input(
            "Age", min_value=0.0, max_value=100.0, value=25.0, step=1.0
        )
        fare = st.number_input(
            "Ticket fare", min_value=0.0, max_value=1000.0,
            value=15.0, step=1.0,
        )
    with col2:
        siblings_spouses = st.number_input(
            "Siblings / spouses aboard", min_value=0, max_value=10,
            value=0, step=1,
        )
        parents_children = st.number_input(
            "Parents / children aboard", min_value=0, max_value=10,
            value=0, step=1,
        )
        embarked = st.selectbox(
            "Port of embarkation",
            options=["S", "C", "Q"],
            format_func=lambda value: {
                "S": "Southampton (S)",
                "C": "Cherbourg (C)",
                "Q": "Queenstown (Q)",
            }[value],
        )

    submitted = st.form_submit_button("Predict survival")


if submitted:
    passenger = pd.DataFrame(
        [
            {
                "Pclass": passenger_class,
                "Sex": sex,
                "Age": age,
                "SibSp": siblings_spouses,
                "Parch": parents_children,
                "Fare": fare,
                "Embarked": embarked,
            }
        ]
    )

    prediction = int(model.predict(passenger)[0])
    probabilities = model.predict_proba(passenger)[0]
    survival_probability = float(probabilities[1])

    st.divider()
    if prediction == 1:
        st.success("Model prediction: Survived")
    else:
        st.warning("Model prediction: Did not survive")

    st.metric("Estimated survival probability", f"{survival_probability:.1%}")
    st.caption(
        "The percentage is the model's estimated probability for the 'Survived' "
        "class. It should not be interpreted as certainty."
    )
