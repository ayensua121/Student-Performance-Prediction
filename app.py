import streamlit as st
import pandas as pd
import numpy as np
import joblib
from scipy.sparse import hstack

# Load our saved machine learning model
model_package = joblib.load("student_performance_model.pkl")

model = model_package["model"]
scaler = model_package["scaler"]
numeric_imputer = model_package["numeric_imputer"]
categorical_imputer = model_package["categorical_imputer"]
encoder = model_package["encoder"]

numeric_features = model_package["numeric_features"]
categorical_features = model_package["categorical_features"]


st.title("Student Performance Prediction System")

st.write(
    "Enter the student's information below "
    "to predict whether they are likely to pass or fail."
)


st.header("Student Information")

with st.form("student_form"):

    st.subheader("Academic and Personal Details")

    numeric_input = {}

    for feature in numeric_features:
        default_value = float(
            numeric_imputer.statistics_[numeric_features.index(feature)]
        )

        numeric_input[feature] = st.number_input(
            feature.replace("_", " "),
            min_value=0.0,
            value=default_value
        )

    categorical_input = {}

    for i, feature in enumerate(categorical_features):
        categorical_input[feature] = st.selectbox(
            feature.replace("_", " "),
            encoder.categories_[i].tolist()
        )

    submit = st.form_submit_button("Predict Performance") 

if submit:
    numeric_df = pd.DataFrame([numeric_input])
    categorical_df = pd.DataFrame([categorical_input])

    numeric_processed = numeric_imputer.transform(numeric_df)
    categorical_processed = categorical_imputer.transform(categorical_df)

    categorical_encoded = encoder.transform(categorical_processed)

    final_input = hstack([
        numeric_processed,
        categorical_encoded
    ]).toarray()

    scaled_input = scaler.transform(final_input)

    prediction = model.predict(scaled_input)

    st.subheader("Prediction Result")

    if prediction[0] == "Pass":
        st.success("The student is predicted to PASS.")
    else:
        st.error("The student is predicted to FAIL.")