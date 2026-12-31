import streamlit as st
import pandas as pd
import joblib
from scipy.sparse import hstack

# Page setup
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Professional navy, white and gold theme
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp {
    background: #F4F6F9;
    color: #17243A;
}
.block-container {
    max-width: 1120px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}
.hero {
    background: linear-gradient(120deg, #101F3C 0%, #19345B 100%);
    padding: 2.2rem 2.5rem;
    border-radius: 18px;
    border-bottom: 5px solid #D6AD55;
    margin-bottom: 1.8rem;
    color: white;
}
.hero-eyebrow {
    color: #E5C477;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 0.55rem;
}
.hero h1 {
    color: white;
    font-size: 2.15rem;
    line-height: 1.2;
    margin: 0;
    font-weight: 800;
}
.hero p {
    color: #D8E0EC;
    margin: 0.7rem 0 0 0;
    font-size: 1rem;
}
.section-heading {
    color: #172B4D;
    font-size: 1.25rem;
    font-weight: 700;
    margin: 0.5rem 0 0.2rem 0;
}
.section-subtitle {
    color: #66758A;
    font-size: 0.92rem;
    margin-bottom: 1rem;
}
.form-card {
    background: #FFFFFF;
    border: 1px solid #E0E6EE;
    border-radius: 16px;
    padding: 1.35rem 1.5rem 0.5rem 1.5rem;
    box-shadow: 0 8px 25px rgba(16, 31, 60, 0.06);
}
div[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid #E0E6EE;
    border-radius: 16px;
    padding: 1.4rem 1.5rem 1.2rem 1.5rem;
    box-shadow: 0 8px 25px rgba(16, 31, 60, 0.06);
}
div[data-testid="stForm"] label {
    color: #263B5B;
    font-weight: 600;
}
div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] div[data-baseweb="select"] {
    border-radius: 8px;
}
.stButton button, div[data-testid="stFormSubmitButton"] button {
    background: #D6AD55;
    color: #14233D;
    border: none;
    border-radius: 9px;
    padding: 0.65rem 1.5rem;
    font-weight: 800;
    min-height: 2.8rem;
}
.stButton button:hover, div[data-testid="stFormSubmitButton"] button:hover {
    background: #E5C477;
    color: #101F3C;
    border: none;
}
.result-card {
    background: #FFFFFF;
    border: 1px solid #E0E6EE;
    border-left: 6px solid #23845A;
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin-top: 1.4rem;
    box-shadow: 0 8px 25px rgba(16, 31, 60, 0.06);
}
.result-card.fail {
    border-left-color: #B84A4A;
}
.result-label {
    color: #68778B;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 1.3px;
    text-transform: uppercase;
}
.result-pass {
    color: #19734D;
    font-size: 1.35rem;
    font-weight: 800;
    margin-top: 0.3rem;
}
.result-fail {
    color: #A83C3C;
    font-size: 1.35rem;
    font-weight: 800;
    margin-top: 0.3rem;
}
.footer {
    color: #7B8797;
    text-align: center;
    font-size: 0.8rem;
    margin-top: 2rem;
}
</style>
""", unsafe_allow_html=True)

# Load the saved model and preprocessing tools
model_package = joblib.load("student_performance_model.pkl")

model = model_package["model"]
scaler = model_package["scaler"]
numeric_imputer = model_package["numeric_imputer"]
categorical_imputer = model_package["categorical_imputer"]
encoder = model_package["encoder"]

numeric_features = model_package["numeric_features"]
categorical_features = model_package["categorical_features"]

# Header
st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">Academic Decision Support</div>
    <h1>Student Performance Prediction System</h1>
    <p>Enter the student's details below to estimate their likely final examination outcome.</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-heading">Student Information</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-subtitle">Complete the academic and personal details to generate a prediction.</div>',
    unsafe_allow_html=True
)

# Student information form
with st.form("student_form"):
    left_col, right_col = st.columns(2, gap="large")

    numeric_input = {}
    categorical_input = {}

    with left_col:
        st.markdown("**Academic and Personal Details**")
        for feature in numeric_features:
            default_value = float(
                numeric_imputer.statistics_[numeric_features.index(feature)]
            )
            label = feature.replace("_", " ")
            numeric_input[feature] = st.number_input(
                label,
                min_value=0.0,
                value=default_value
            )

    with right_col:
        st.markdown("**Additional Information**")
        for i, feature in enumerate(categorical_features):
            categorical_input[feature] = st.selectbox(
                feature.replace("_", " "),
                encoder.categories_[i].tolist()
            )

    st.markdown("")
    submit = st.form_submit_button("Predict Student Performance", use_container_width=True)

# Prediction
if submit:
    numeric_df = pd.DataFrame([numeric_input], columns=numeric_features)
    categorical_df = pd.DataFrame([categorical_input], columns=categorical_features)

    numeric_processed = numeric_imputer.transform(numeric_df)
    categorical_processed = categorical_imputer.transform(categorical_df)
    categorical_encoded = encoder.transform(categorical_processed)

    final_input = hstack([
        numeric_processed,
        categorical_encoded
    ]).toarray()

    scaled_input = scaler.transform(final_input)
    prediction = model.predict(scaled_input)

    if prediction[0] == "Pass":
        st.markdown("""
        <div class="result-card">
            <div class="result-label">Prediction Result</div>
            <div class="result-pass">The student is predicted to PASS.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="result-card fail">
            <div class="result-label">Prediction Result</div>
            <div class="result-fail">The student is predicted to FAIL.</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown(
    '<div class="footer">Student Performance Prediction System</div>',
    unsafe_allow_html=True
)
