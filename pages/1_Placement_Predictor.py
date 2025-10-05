import streamlit as st
import joblib
import numpy as np
import pandas as pd
import shap
import time
import matplotlib.pyplot as plt

st.set_page_config(page_title="Placement Predictor", layout="wide")

# --- Load Assets ---
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('placement_model.joblib')
        scaler = joblib.load('scaler.joblib')
        explainer = shap.TreeExplainer(model)
        return model, scaler, explainer
    except FileNotFoundError:
        return None, None, None

model, scaler, explainer = load_assets()

if model is None:
    st.error("🚨 Model files not found. Make sure all .joblib files are in the main app directory.")
    st.stop()

# --- Sidebar ---
with st.sidebar:
    st.header("👨‍🎓 Student Profile")
    feature_names = ['IQ', 'Prev_Sem_Result', 'CGPA', 'Academic_Performance', 'Internship_Experience', 'Extra_Curricular_Score', 'Communication_Skills', 'Projects_Completed']
    cgpa = st.slider('CGPA', 4.0, 10.0, 7.5)
    iq = st.slider('IQ', 40, 160, 100)
    projects = st.slider('Projects Completed', 0, 10, 3)
    internship = st.selectbox('Has Internship Experience?', ('No', 'Yes'), index=1)
    comm_skills = st.slider('Communication Skills (1-10)', 1, 10, 7)
    academic_perf = st.slider('Academic Performance (1-10)', 1, 10, 5)
    prev_sem_result = st.slider('Previous Semester Grade', 4.0, 10.0, 7.0)
    extra_curricular = st.slider('Extra Curricular Score (1-10)', 0, 10, 5)
    predict_button = st.button('🔮 Predict Placement', use_container_width=True)

# --- Main Page ---
st.title("Single Prediction: Will the Student Get Placed?")

if 'prediction_made' not in st.session_state:
    st.session_state.prediction_made = False

if predict_button:
    with st.spinner('🧠 Analyzing...'):
        time.sleep(1)
        internship_numeric = 1 if internship == 'Yes' else 0
        input_data_df = pd.DataFrame([[iq, prev_sem_result, cgpa, academic_perf, internship_numeric, extra_curricular, comm_skills, projects]], columns=feature_names)
        input_scaled = scaler.transform(input_data_df)
        prediction = model.predict(input_scaled)
        prediction_proba = model.predict_proba(input_scaled)
        shap_values = explainer(input_scaled)
        
        st.session_state.prediction_made = True
        st.session_state.prediction = prediction
        st.session_state.prediction_proba = prediction_proba
        st.session_state.shap_explanation = shap_values[0, :, 1]

# --- Display Area ---
tab1, tab2 = st.tabs(["Prediction Result", "Prediction Explanation (SHAP)"])

with tab1:
    st.header("Prediction Outcome")
    if st.session_state.prediction_made:
        if st.session_state.prediction[0] == 1:
            st.success('**Result: This student is likely to be PLACED!**', icon="✅")
            st.metric(label="Placement Probability", value=f"{st.session_state.prediction_proba[0][1]*100:.2f}%")
            st.balloons()
        else:
            st.error('**Result: This student is UNLIKELY to be placed.**', icon="❌")
            st.metric(label="Placement Probability", value=f"{st.session_state.prediction_proba[0][1]*100:.2f}%")
    else:
        st.info("Enter student details and click 'Predict'.")

with tab2:
    st.header("Why Was This Prediction Made?")
    if st.session_state.prediction_made:
        st.write("This waterfall plot shows how each feature contributed to the final prediction.")
        base_value = float(explainer.expected_value[1])
        shap_explanation_for_plot = shap.Explanation(
            values=st.session_state.shap_explanation.values, base_values=base_value,
            data=st.session_state.shap_explanation.data, feature_names=feature_names
        )
        fig, ax = plt.subplots()
        shap.plots.waterfall(shap_explanation_for_plot, show=False)
        st.pyplot(fig)
    else:
        st.info("Click 'Predict' to see the explanation.")