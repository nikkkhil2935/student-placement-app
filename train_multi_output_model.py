import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import joblib

print("--- Starting Multi-Output Model Training ---")

# --- 1. Load and Prepare the Data ---
file_path = 'college_student_placement_dataset.csv'
df = pd.read_csv(file_path)

df['Placement_numeric'] = df['Placement'].map({'Yes': 1, 'No': 0})
df['Internship_Experience_numeric'] = df['Internship_Experience'].map({'Yes': 1, 'No': 0})

# --- 2. Define Features (X) and Multiple Targets (y) ---
features = [
    'IQ', 
    'Prev_Sem_Result', 
    'Academic_Performance', 
    'Extra_Curricular_Score', 
    'Communication_Skills', 
    'Projects_Completed'
]
X = df[features]

targets = ['Placement_numeric', 'CGPA', 'Internship_Experience_numeric']
y = df[targets]

# --- 3. Create and Fit the Scaler on the Feature Data ---
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- 4. Train the Final Model on the ENTIRE Dataset ---
print("Training the Random Forest Regressor...")
multi_output_model = RandomForestRegressor(n_estimators=20, random_state=42, n_jobs=-1)
multi_output_model.fit(X_scaled, y)
print("Training complete!")

# --- 5. Save the Model and the Scaler ---
joblib.dump(multi_output_model, 'multi_output_model.joblib')
joblib.dump(scaler, 'multi_output_scaler.joblib')

print("\nMulti-output model and scaler have been saved successfully!")
print("Files created: 'multi_output_model.joblib' and 'multi_output_scaler.joblib'")