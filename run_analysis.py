import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

print("--- Starting Clustering Analysis ---")

# --- 1. Load and Prepare the Data ---
file_path = 'college_student_placement_dataset.csv'
df = pd.read_csv(file_path)

df['Placement_numeric'] = df['Placement'].map({'Yes': 1, 'No': 0})
df['Internship_Experience_numeric'] = df['Internship_Experience'].map({'Yes': 1, 'No': 0})

features_for_clustering = [
    'IQ', 'Prev_Sem_Result', 'CGPA', 'Academic_Performance', 
    'Internship_Experience_numeric', 'Extra_Curricular_Score', 
    'Communication_Skills', 'Projects_Completed'
]
df_cluster = df[features_for_clustering].copy()

scaler = StandardScaler()
df_scaled = scaler.fit_transform(df_cluster)

# --- 2. The Elbow Method ---
print("--- Finding the optimal number of clusters (k)... ---")
inertia = []
k_range = range(1, 11)
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(df_scaled)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(10, 6))
plt.plot(k_range, inertia, marker='o', linestyle='--')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k')
plt.xticks(k_range)
plt.grid(True)
plt.savefig('elbow_plot.png')
print("--- 'elbow_plot.png' has been saved. ---")

# --- 3. Run K-Means and Save Results ---
optimal_k = 4 
print(f"--- Running K-Means with k={optimal_k} ---")
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['Student_Persona'] = kmeans.fit_predict(df_scaled)

persona_analysis = df.groupby('Student_Persona')[features_for_clustering + ['Placement_numeric']].mean()
persona_analysis.round(2).to_csv('persona_analysis.csv')
print("--- 'persona_analysis.csv' has been saved. ---")
print("\nAnalysis complete!")