import streamlit as st
import requests

st.title("Loan Approval Prediction System")


# User Inputs
age= st.number_input("age", min_value=0)
sex= st.number_input("sex", min_value=0)
cp= st.number_input("cp", min_value=0)
trestbps= st.number_input("trestbps", min_value=0)
chol= st.number_input("chol", min_value=0)
fbs= st.number_input("fbs", min_value=0)
restecg= st.number_input("restecg", min_value=0)
thalach= st.number_input("thalach", min_value=0)
exang= st.number_input("exang", min_value=0)
oldpeak= st.number_input("oldpeak", min_value=0)
slope= st.number_input("slope", min_value=0)
ca= st.number_input("ca", min_value=0)
thal= st.number_input("thal", min_value=0)
target= st.number_input("target", min_value=0)

# Predict Button
if st.button("Predict Loan Status"):

    payload = {
        "cp": 1,
        "trestbps": 2,
        "chol": 3,
        "fbs": 4,
        "restecg": 5,
        "thalach": 6,
        "exang": 7,
        "oldpeak": 8,
        "slope": 9,
        "ca": 0,
        "thal": 1
    }

    # API Call
    response = requests.post("http://127.0.0.1:8000/predict", json=payload)

    result = response.json()

    st.subheader(f"Prediction: {result['prediction']}")

    st.write(f"Approval Probability: {result['approval_probability']}")
