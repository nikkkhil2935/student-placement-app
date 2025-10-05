import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Data Insights", layout="wide")

st.title("🔍 Overall Data Insights")
st.write("This page shows insights derived from analyzing the entire student dataset.")

# --- Load Assets ---
@st.cache_resource
def load_data_insights():
    try:
        persona_df = pd.read_csv('persona_analysis.csv')
        model = joblib.load('placement_model.joblib')
        return persona_df, model
    except FileNotFoundError:
        return None, None

persona_df, model = load_data_insights()

if persona_df is None or model is None:
    st.error("🚨 Analysis files not found! Please run the `run_analysis.py` script first.")
    st.stop()

tab1, tab2 = st.tabs(["Student Personas (Clustering)", "Overall Feature Importance"])

with tab1:
    st.header("Automatically Discovered Student Groups")
    st.write("Using K-Means Clustering, the model found 4 distinct 'personas' in the data. The table shows the average profile for each group.")
    
    # Style the dataframe for better readability
    st.dataframe(persona_df.style.highlight_max(axis=0, color='#d4edda').highlight_min(axis=0, color='#f8d7da'), use_container_width=True)
    
    with st.expander("How were these groups found? (The Elbow Method)"):
        st.image('elbow_plot.png', caption="The 'elbow' at k=4 suggests four distinct groups is a good choice for this data.")

with tab2:
    st.header("Key Predictive Factors for Placement")
    
    feature_names = [
        'IQ', 'Prev_Sem_Result', 'CGPA', 'Academic_Performance', 
        'Internship_Experience', 'Extra_Curricular_Score', 
        'Communication_Skills', 'Projects_Completed'
    ]
    importances = model.feature_importances_
    feature_importance_df = pd.DataFrame({'Importance': importances}, index=feature_names)
    
    st.bar_chart(feature_importance_df.sort_values(by='Importance', ascending=True))
    st.markdown("This chart shows which factors the main placement model found most influential across the entire dataset.")