import streamlit as st
import pandas as pd
import pickle

st.title(" Diabetes Prediction App")
st.write("Predict the risk of diabetes based on your health details using a trained Machine Learning model.")

model = pickle.load(open('diabetes_model.pkl', 'rb'))

st.header(" Enter Your Health Details:")

gender = st.selectbox("Gender", ["Male", "Female"])
age = st.number_input("Age", 0, 100, 25)
bmi = st.number_input("BMI (Body Mass Index)", 0.0, 50.0, 22.5)
glucose = st.number_input("Glucose Level (mg/dL)", 0.0, 300.0, 100.0)
bp = st.number_input("Blood Pressure (mmHg)", 0.0, 200.0, 80.0)
insulin = st.number_input("Insulin Level", 0.0, 300.0, 100.0)
fh = st.selectbox("Family History of Diabetes", ["Yes", "No"])
pa = st.selectbox("Physical Activity Level", ["Low", "Medium", "High"])
smoking = st.selectbox("Do You Smoke?", ["Yes", "No"])

if st.button("Predict"):
    user_data = pd.DataFrame([{
        'Gender': gender,
        'Age': age,
        'BMI': bmi,
        'Glucose': glucose,
        'BloodPressure': bp,
        'Insulin': insulin,
        'FamilyHistory': fh,
        'PhysicalActivity': pa,
        'Smoking': smoking
    }])

    result = model.predict(user_data)[0]

    if result == 'Yes':
        st.error(" You may be at risk of Diabetes. Please consult a healthcare professional for further diagnosis.")
    else:
        st.success(" You seem to have no current risk of Diabetes. Keep maintaining a healthy lifestyle!")


