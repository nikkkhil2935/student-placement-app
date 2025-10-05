import streamlit as st
import joblib
import numpy as np
import pandas as pd
import time

st.set_page_config(page_title="Profile Forecaster", layout="wide")

# --- Load Assets ---
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('multi_output_model.joblib')
        scaler = joblib.load('multi_output_scaler.joblib')
        return model, scaler
    except FileNotFoundError:
        return None, None

model, scaler = load_assets()

if model is None or scaler is None:
    st.error("🚨 Multi-output model/scaler not found. Please run the `train_multi_output_model.py` script first.")
    st.stop()

# --- Sidebar for User Inputs ---
with st.sidebar:
    st.header("👨‍🎓 Student's Current Profile")
    st.write("Enter the known details of the student.")
    
    iq = st.slider('IQ', 40, 160, 100)
    prev_sem_result = st.slider('Previous Semester Grade', 4.0, 10.0, 7.0)
    projects = st.slider('Projects Completed', 0, 10, 3)
    comm_skills = st.slider('Communication Skills (1-10)', 1, 10, 7)
    academic_perf = st.slider('Academic Performance (1-10)', 1, 10, 5)
    extra_curricular = st.slider('Extra Curricular Score (1-10)', 0, 10, 5)
    
    predict_button = st.button('✨ Generate Forecast', use_container_width=True)

# --- Main Page Layout ---
st.title("Multi-Output Profile Forecaster")
st.markdown("This tool forecasts a student's **CGPA**, **Internship Chance**, and **Placement Chance** all at once.")
st.header("Forecast Results")

if predict_button:
    with st.spinner('Forecasting...'):
        time.sleep(1)
        input_data = np.array([[iq, prev_sem_result, academic_perf, extra_curricular, comm_skills, projects]])
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]
        
        placement_prob, predicted_cgpa, internship_prob = prediction[0], prediction[1], prediction[2]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(label="Placement Chance", value=f"{placement_prob*100:.1f}%")
            st.progress(int(placement_prob*100))
        with col2:
            st.metric(label="Predicted Final CGPA", value=f"{predicted_cgpa:.2f}")
            st.progress(int(predicted_cgpa*10))
        with col3:
            st.metric(label="Internship Chance", value=f"{internship_prob*100:.1f}%")
            st.progress(int(internship_prob*100))
else:
    st.info("Enter details in the sidebar and click 'Generate Forecast'.")