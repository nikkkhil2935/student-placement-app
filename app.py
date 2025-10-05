import streamlit as st

st.set_page_config(
    page_title="Student Placement Analysis Suite",
    page_icon="🚀",
    layout="wide"
)

st.title("🎓 Welcome to the Student Placement Analysis Suite!")

st.markdown("""
This application is an end-to-end machine learning project designed to analyze and predict student placement outcomes. It combines several advanced techniques into a suite of easy-to-use tools.

---

### What's Inside?

Use the navigation menu on the left to explore the different pages:

1.  **Placement Predictor:**
    - Predicts whether a specific student will get placed.
    - Uses a Random Forest model with **99.96% accuracy**.
    - Includes a **SHAP analysis** to explain *why* the prediction was made.

2.  **Profile Forecaster:**
    - A more advanced multi-output model.
    - Predicts a student's final **CGPA**, their chances of getting an **internship**, and their final **placement** all at once.

3.  **Data Insights:**
    - Explores the entire dataset to find hidden patterns.
    - Shows which features are most important for prediction overall.
    - Displays "Student Personas" discovered using **K-Means Clustering**, an unsupervised learning technique.

---

This project demonstrates data exploration, model training, evaluation, and deployment in an interactive web application.
""")