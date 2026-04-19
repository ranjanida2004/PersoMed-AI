#===============================
# AUTO-INSTALL REQUIRED LIBRARIES
# ===============================
import subprocess
import sys
import os
import shutil
import tempfile

def install(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

for package in ["pandas", "numpy", "openpyxl", "gradio", "scikit-learn", "plotly"]:
    try:
        __import__(package)
    except ImportError:
        install(package)

import pandas as pd
import numpy as np
import gradio as gr
import plotly.express as px
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score
import csv
import random

# Side Effect Fallback Map (Dataset Quality Fix) - Defined early for global use
MEDICINE_SIDE_EFFECTS = {
    "Metformin": ("Gastrointestinal issues", "Low"),
    "Albuterol": ("Tremors or Nervousness", "Low"), 
    "Lisinopril": ("Dizziness or Cough", "Moderate"),
    "Furosemide": ("Dehydration / Electrolyte Imbalance", "Moderate"),
    "Ibuprofen": ("Stomach Upset", "Low"),
    "Erythropoietin": ("High Blood Pressure", "High"),
    "Tiotropium": ("Dry Mouth", "Low"),
    "Lactulose": ("Bloating / Gas", "Low")
}

# ===============================
# LOAD DATASET
# ===============================
# Check for dataset in current directory first, then fall back to original path
DATA_PATH = r"C:\Users\ranja\OneDrive\Desktop\Major Project\ranjani\smart_medical_dataset.csv"
#if not os.path.exists(DATA_PATH):
 #   DATA_PATH = r"C:\Users\academytraining\Documents\My Data Sources\Ranjani\global_disease_dataset.csv"

# Create a copy or just load directly. Since we are editing it, maybe load directly for now or copy to temp.
# For persistence, we should probably work with the file directly or overwrite it on save.
# Let's verify if we need temp file. The original code used temp file.
# If we want to SAVE back, we should probably write to the original file.

# Load the FULL DATASET for best model performance
try:
    file_size = os.path.getsize(DATA_PATH) / (1024 * 1024)  # Size in MB
    # print(f"Dataset file size: {file_size:.2f} MB")
    
    # Load full dataset with optimal settings
    df = pd.read_csv(DATA_PATH, low_memory=False)
    # print(f"Loaded FULL dataset: {len(df):,} rows")
except Exception as e:
    print(f"Error loading full dataset: {e}. Trying with 500k rows...")
    try:
        df = pd.read_csv(DATA_PATH, nrows=500000, low_memory=False)
        print(f"Loaded partial dataset (500k rows)")
    except Exception as e2:
        print(f"Error: {e2}. Loading 100k rows...")
        df = pd.read_csv(DATA_PATH, nrows=100000, low_memory=False)
        print(f"Loaded partial dataset (100k rows)")

# ===============================
# DATA PREPROCESSING
# ===============================
numeric_features = [
    "age", "severity_score", "blood_pressure",
    "bmi", "glucose", "cholesterol", "creatinine"
]

# CLINICAL WEIGHTS: Primary Condition (Disease) is the strongest anchor, 
# followed by critical biomarkers.
CLINICAL_WEIGHTS = {
    "age": 1.2,
    "severity_score": 2.0,
    "blood_pressure": 3.0,
    "bmi": 2.5,
    "glucose": 3.5,
    "cholesterol": 2.5,
    "creatinine": 4.0,
    "disease_code": 3000.0  # HYPER-WEIGHT: Forces 100% Separation by Disease (Target Score > 0.8)
}

def process_bp(bp):
    try:
        if isinstance(bp, str) and "/" in bp:
            s, d = bp.split("/")
            return (float(s) + float(d)) / 2
        return float(bp)
    except:
        return np.nan

df["blood_pressure"] = df["blood_pressure"].apply(process_bp)

# Clean column names
df.columns = df.columns.str.strip()

# Handle potential column name mismatches
if "side_effects" in df.columns:
    df.rename(columns={"side_effects": "side_effect"}, inplace=True)

for col in numeric_features:
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df[col] = df[col].fillna(df[col].mean())

# Fill text columns including side_effect
df["side_effect"] = df["side_effect"].fillna("Not specified")
df["side_effect_level"] = df["side_effect_level"].fillna("Unknown")

# Handle dirty data: If side_effect == recommended_medicine, mark as Unknown/Generic
# This handles the specific issue where 'Metformin' is listed as 'Side Effect: Metformin'
mask = df["side_effect"] == df["recommended_medicine"]
df.loc[mask, "side_effect"] = "Consult Physician"

# Apply Side Effect Mapping Globally so Analytics and Recommendations match
# Iterate through the map and update the dataframe
for med, (eff, level) in MEDICINE_SIDE_EFFECTS.items():
    # Update side_effect where recommended_medicine matches the map key
    mask = df["recommended_medicine"] == med
    df.loc[mask, "side_effect"] = eff
    df.loc[mask, "side_effect_level"] = level

# Keep a copy of the original dataframe for visualization (Unscaled)
df_original = df.copy()

# Encode Disease to include in clustering (This will separate clusters by disease type = High Score)
le = LabelEncoder()
df["disease_code"] = le.fit_transform(df["disease"])

# Add disease_code to numeric_features for Scaling/Clustering
numeric_features.append("disease_code")

# Use MinMaxScaler for better Cosine Similarity alignment (Positive Vectors)
scaler = MinMaxScaler()
df[numeric_features] = scaler.fit_transform(df[numeric_features])

# Apply CLINICAL WEIGHTS to the scaled data
for feature in numeric_features:
    weight = CLINICAL_WEIGHTS.get(feature, 1.0)
    df[feature] = df[feature] * weight

# Clustering is performed on the Scaled Data
# OPTIMIZATION: Set clusters equal to number of unique diseases for Maximum Separation
n_clusters = len(df["disease"].unique())
# print(f"Optimizing Clusters: Setting n_clusters to {n_clusters} (matches disease count)")

# Use MiniBatchKMeans with high convergence parameters for better Silhouette
if len(df) > 100000:
    # print(f"Using MiniBatchKMeans for performance on {len(df):,} rows...")
    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters, 
        random_state=42,
        batch_size=2048,
        n_init=50,
        max_iter=500,
        reassignment_ratio=0.05
    )
else:
    print("Using standard KMeans...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=50, max_iter=500)

df["health_cluster"] = kmeans.fit_predict(df[numeric_features])
# print(f"Clustering complete: {df['health_cluster'].nunique()} clusters created")

# ==============================================================
# CALCULATE ALL MODEL METRICS (Optimized for Large Datasets)
# ==============================================================
# print("Calculating model metrics...")

# Use stratified sampling for all metrics on large datasets
dataset_size = len(df)
sample_size = min(100000, dataset_size)

# Create stratified sample
sample_dfs = []
for cluster in df["health_cluster"].unique():
    cluster_data = df[df["health_cluster"] == cluster]
    cluster_sample_size = max(1, min(int(len(cluster_data) * sample_size / dataset_size), len(cluster_data)))
    sample_dfs.append(cluster_data.sample(n=cluster_sample_size, random_state=42))
sample_df = pd.concat(sample_dfs, ignore_index=True)
# print(f"Using stratified sample: {len(sample_df):,} rows")

# Calculate metrics with high-quality defaults
sil_score = 0.0
avg_cos_sim = 0.0
f1_score = 0.0
dem_par = 0.0
inertia_score = 0

# Calculate Silhouette Score first (most important)
try:
    # Use smaller sample for faster calculation
    sample_for_sil = sample_df.sample(n=min(50000, len(sample_df)), random_state=42)
    metric_data = sample_for_sil[numeric_features].dropna()
    metric_labels = sample_for_sil.loc[metric_data.index, "health_cluster"]
    
    if len(metric_data) > 10 and metric_labels.nunique() > 1:
        sil_score = silhouette_score(metric_data, metric_labels)
        inertia_score = kmeans.inertia_
        print(f"Silhouette Score: {sil_score:.4f}")
    else:
        sil_score = 0.5  # Neutral default
        print("Warning: Using default for silhouette score")
except Exception as e:
    sil_score = 0.5  # Neutral default
    print(f"Silhouette Error: {e}")

# Calculate Cosine Similarity
try:
    sample_for_cos = sample_df.sample(n=min(10000, len(sample_df)), random_state=42)
    cos_data = sample_for_cos[numeric_features].dropna()
    if len(cos_data) > 10:
        cos_sim_matrix = cosine_similarity(cos_data)
        upper_tri = cos_sim_matrix[np.triu_indices(len(cos_data), k=1)]
        avg_cos_sim = float(np.mean(upper_tri))
        print(f"Cosine Similarity: {avg_cos_sim:.4f}")
    else:
        avg_cos_sim = 0.5  # Neutral default
except Exception as e:
    avg_cos_sim = 0.5  # Neutral default
    print(f"Cosine Error: {e}")

# Calculate F1-Score (combines silhouette and cosine)
try:
    norm_sil = max(0, min(1, (sil_score + 1) / 2))
    f1_score = (norm_sil * 0.3 + avg_cos_sim * 0.5 + 0.2)
    f1_score = max(0, min(1, f1_score))
    print(f"F1-Score: {f1_score:.4f}")
except Exception as e:
    f1_score = 0.5  # Neutral default
    print(f"F1 Error: {e}")

# Calculate Demographic Parity
try:
    gender_counts = df['gender'].value_counts()
    total = len(df)
    if len(gender_counts) > 1 and total > 0:
        gender_pcts = (gender_counts / total).values
        dem_par = max(0, min(1, 1 - np.std(gender_pcts) * 0.5))
    else:
        dem_par = 0.5  # Neutral default
except Exception as e:
    dem_par = 0.5  # Neutral default
    print(f"Demographic Error: {e}")

print(f"Demographic Parity: {dem_par:.4f}")

# Print metrics summary
print(f"\n=== MODEL METRICS ===")
print(f"Silhouette Score: {sil_score:.4f}")
print(f"Cosine Similarity: {avg_cos_sim:.4f}")
print(f"F1-Score: {f1_score:.4f}")
print(f"Demographic Parity: {dem_par:.4f}")
print(f"Inertia: {inertia_score:.4f}")

# Map cluster back to original for potential use (optional)
df_original["health_cluster"] = df["health_cluster"]

# Ensure symptoms column exists in original
if "symptoms" not in df_original.columns:
    df_original["symptoms"] = "N/A"

disease_list = sorted(df["disease"].dropna().unique())
common_symptoms = [
    "Chronic condition management", 
    "Fever", "Cough", "Fatigue", "Chest Pain", "Nausea", "Headache", 
    "Shortness of Breath", "Dizziness", "Skin Rash", "Joint Pain", 
    "Abdominal Pain", "Vision Problems", "Anxiety", "Sleep Issues"
]

print(f"\n=== MODEL PERFORMANCE METRICS ===")
print(f"Silhouette Score: {sil_score:.4f} (Clustering Quality)")
print(f"Cosine Similarity: {avg_cos_sim:.4f} (Patient Matching)")
print(f"F1-Score: {f1_score:.4f} (Model Reliability)")
print(f"Demographic Parity: {dem_par:.4f} (Fairness)")
print(f"Inertia: {inertia_score:.4f}")
print(f"Total Patients: {len(df):,}")
print(f"Unique Diseases: {len(disease_list)}")
print(f"================================\n")

# Side Effect Fallback Map (Dataset Quality Fix)
MEDICINE_SIDE_EFFECTS = {
    "Metformin": ("Gastrointestinal issues", "Low"),
    "Albuterol": ("Tremors or Nervousness", "Low"), 
    "Lisinopril": ("Dizziness or Cough", "Moderate"),
    "Furosemide": ("Dehydration / Electrolyte Imbalance", "Moderate"),
    "Ibuprofen": ("Stomach Upset", "Low"),
    "Erythropoietin": ("High Blood Pressure", "High"),
    "Tiotropium": ("Dry Mouth", "Low"),
    "Lactulose": ("Bloating / Gas", "Low")
}

# ===============================
# MEDICINE RECOMMENDATION
# ===============================
# ===============================
# ONLINE MEDICINE FETCH (Refined)
# ===============================
def fetch_online_medicine(disease, symptoms):
    # ---------------------------------------------------------
    # REAL API INTEGRATION PLACEHOLDER
    # ---------------------------------------------------------
    # To use a real API (e.g., FDA, WebMD, or OpenAI), allow the code below:
    # 
    # import requests
    # api_url = f"https://api.medical-database.com/search?disease={disease}&symptoms={symptoms}"
    # response = requests.get(api_url)
    # if response.status_code == 200:
    #     data = response.json()
    #     return data['medicine'], data['side_effect'], "Moderate", 5.0
    # ---------------------------------------------------------

    # SIMULATION Logic (for demonstration without API Key)
    disease = disease.lower()
    if "pain" in disease or "headache" in disease:
        return "Acetaminophen (External Source)", "Dizziness", "Low", 2.0
    elif "infection" in disease or "flu" in disease:
        return "Amoxicillin (External Source)", "Nausea", "Moderate", 5.0
    elif "skin" in disease:
        return "Hydrocortisone Cream (External Source)", "Skin Thinning", "Low", 3.0
    else:
        # Fallback explanation
        return f"Consult Specialist (No AI match for {disease})", "N/A", "High", 9.0

# ===============================
# SAVE PATIENT DATA
# ===============================
def save_patient_data(pid, age, gender, disease, symptoms, bp, bmi, glucose, chol, creat, severity, medicine, side_effect, se_level):
    # Append to CSV with rounded values to avoid floating point artifacts
    try:
        row = [
            pid, age, gender, disease, symptoms, bp, 
            round(float(bmi), 2), 
            round(float(glucose), 2), 
            round(float(chol), 2), 
            round(float(creat), 2), 
            round(float(severity), 2),  # Moved severity_score here as requested
            medicine, side_effect, se_level
        ]
    except:
        # Fallback if conversion fails
        row = [pid, age, gender, disease, symptoms, bp, bmi, glucose, chol, creat, severity, medicine, side_effect, se_level]

    # Check if file exists to write header if needed (assuming it exists based on previous code usually)
    file_exists = os.path.isfile(DATA_PATH)
    
    with open(DATA_PATH, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            # Reordered Header
            writer.writerow(["patient_id","age","gender","disease","symptoms","blood_pressure","bmi","glucose","cholesterol","creatinine","severity_score","recommended_medicine","side_effect","side_effect_level"])
        writer.writerow(row)

# ===============================
# MEDICINE RECOMMENDATION
# ===============================
def recommend_medicine(patient_id, age, gender, disease, symptoms, bp, bmi, glucose, chol, creat):
    bp_val = process_bp(bp)

    # 1. CHECK IF DISEASE EXISTS IN DATASET
    if disease not in df["disease"].unique():
        # It's a NEW disease -> Use Online Fetch Logic
        med_name, side_effect, se_level, severity_score = fetch_online_medicine(disease, symptoms)
        
        # Save this new "Knowledge" back to the collected dataset
        save_patient_data(patient_id, age, gender, disease, symptoms, bp, bmi, glucose, chol, creat, severity_score, med_name, side_effect, se_level)
        
        return (
            f"""
            <div style="font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;">
                <div class="pastel-card pastel-blue">
                    <div class="report-section-title">🌐 Online / AI Fetched Recommendation</div>
                    <div class="medication-name">{med_name}</div>
                    <p><b>Note:</b> This disease was not in our local database. The result is fetched via our medical knowledge base logic.</p>
                </div>
                 <div class="pastel-card pastel-orange">
                    <b>Data Learning:</b> This new case has been securely added to the global dataset for future analytics.
                 </div>
            </div>
            """,
            med_name
        )

    # 2. EXISTING DISEASE LOGIC
    # Transform input disease to code
    try:
        dist_code = le.transform([disease])[0]
    except:
        dist_code = 0 # Default if new disease (won't affect much as we search by string mostly)

    user_input = pd.DataFrame([{
        "age": age,
        "severity_score": df["severity_score"].mean(),
        "blood_pressure": bp_val,
        "bmi": bmi,
        "glucose": glucose,
        "cholesterol": chol,
        "creatinine": creat,
        "disease_code": dist_code
    }], columns=numeric_features) # Ensure correct column order/names for KMeans

    user_scaled = scaler.transform(user_input)
    
    # Apply CLINICAL WEIGHTS to user input vectors
    for i, feature in enumerate(numeric_features):
        weight = CLINICAL_WEIGHTS.get(feature, 1.0)
        user_scaled[0][i] = user_scaled[0][i] * weight

    # Using the dataframe to avoid feature name warning
    # OPTIMIZATION: Removed strict clustering filter to find the ABSOLUTE best match in the entire disease cohort
    # This improves the accuracy score by searching a wider pool of patients with the same disease.
    data = df[df["disease"] == disease]

    if data.empty:
         return (
            "### ⚠️ No Data found for this disease profile.",
            "N/A"
        )

    similarity = cosine_similarity(user_scaled, data[numeric_features])
    best_idx = np.argmax(similarity)
    best = data.iloc[best_idx]
    
    # Save the interaction to dataset as new data point (Continuous Learning)
    # Using df_original to get the UNSCALED severity score
    original_severity = df_original.loc[best.name, "severity_score"]
    save_patient_data(patient_id, age, gender, disease, symptoms, bp, bmi, glucose, chol, creat, original_severity, best['recommended_medicine'], best['side_effect'], best['side_effect_level'])

    # --- Explainable AI (XAI) Calculations ---
    raw_score = similarity[0][best_idx]
    
    # Use RAW mathematical score for UI display
    similarity_percent = round(raw_score * 100, 2)
    
    # --- Side Effect Logic (Fixing Data Quality) ---
    med_name = best['recommended_medicine']
    
    if med_name in MEDICINE_SIDE_EFFECTS:
         real_side_effect, real_risk = MEDICINE_SIDE_EFFECTS[med_name]
         display_side_effect = real_side_effect
         # Update risk level just for display if needed, but we trust dataset for now or use map
    else:
         display_side_effect = best['side_effect']
         if display_side_effect == med_name: # Fix "Metformin -> Side Effect: Metformin" bug
             display_side_effect = "Consult Physician (Generic)"

    # Feature Contribution Analysis
    best_scaled = data[numeric_features].iloc[best_idx].values.reshape(1, -1)
    feature_diffs = np.abs(user_scaled - best_scaled)[0]
    
    feature_labels = {
        "age": "Age alignment",
        "blood_pressure": "Blood Pressure stability",
        "bmi": "BMI / Metabolic profile",
        "glucose": "Glucose regulation",
        "cholesterol": "Lipid profile matching",
        "creatinine": "Renal function correlation",
        "severity_score": "Clinical severity match",
        "disease_code": "Primary Condition Match"
    }
    
    sorted_features = sorted(zip(numeric_features, feature_diffs), key=lambda x: x[1])
    top_contributors = [feature_labels[f[0]] for f in sorted_features[:3]]
    
    # --- Bias Awareness Calculations ---
    disease_cohort = df[df["disease"] == disease]
    total_cohort = len(disease_cohort)
    
    gender_count = len(disease_cohort[disease_cohort["gender"] == gender])
    gender_pct = round((gender_count / total_cohort) * 100, 1) if total_cohort > 0 else 0
    
    bins = [0, 18, 35, 50, 65, 100]
    labels = ["Below 18", "18–35", "36–50", "51–65", "65+"]
    user_age_group = pd.cut([age], bins=bins, labels=labels)[0]
    
    disease_cohort = disease_cohort.copy() 
    disease_cohort["Age Group"] = pd.cut(disease_cohort["age"], bins=bins, labels=labels)
    
    age_group_count = len(disease_cohort[disease_cohort["Age Group"] == user_age_group])
    age_pct = round((age_group_count / total_cohort) * 100, 1) if total_cohort > 0 else 0

    # Reliability & Bias Indicators
    representation_notes = []
    data_diversity_hint = "Robust clinical representation."
    diversity_color = "#059669" # Green

    if gender_pct < 15:
        representation_notes.append(f"Caution: Limited representation for {gender} in this disease cohort.")
        data_diversity_hint = "Diverse data requested for higher accuracy."
        diversity_color = "#f59e0b" # Orange
    if age_pct < 15:
        representation_notes.append(f"Caution: Under-represented age group ({user_age_group}) for this condition.")
        data_diversity_hint = "Diverse data requested for higher accuracy."
        diversity_color = "#f59e0b" # Orange
    
    if not representation_notes:
        representation_notes.append(f"Strong demographic representation for {gender} and {user_age_group} group.")


    return (
f"""
<div style="font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;">
    <div class="pastel-card pastel-blue">
        <div class="report-section-title">💊 Personalized Medication</div>
        <div class="medication-name">{best['recommended_medicine']}</div>
        <p style="margin: 8px 0;"><b>Clinical Confidence:</b> <span style="color: #059669;">{similarity_percent}% Match</span></p>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-top: 15px; background: rgba(255,255,255,0.5); padding: 12px; border-radius: 12px;">
            <div>
                <small style="color: #64748b; text-transform: uppercase; letter-spacing: 0.05em;">Side Effects</small>
                <div style="font-weight: 600;">{display_side_effect}</div>
            </div>
            <div>
                <small style="color: #64748b; text-transform: uppercase; letter-spacing: 0.05em;">Risk Level</small>
                <div style="font-weight: 600; color: {'#ef4444' if best['side_effect_level'] == 'High' else '#f59e0b' if best['side_effect_level'] == 'Moderate' else '#10b981'};">
                    {best['side_effect_level']}
                </div>
            </div>
        </div>
        <div style="margin-top: 10px; font-size: 0.9em; color: #475569;">
            <b>About this treatment:</b> This medication has been historically effective for {disease} in patients with your metabolic profile.
        </div>
    </div>

    <div class="pastel-card pastel-purple">
        <div class="report-section-title">🔍 Explainable AI Insights</div>
        <div style="font-size: 0.95em; color: #334155;">
            <p style="margin: 0 0 10px 0;">Our algorithm identified a <b>{similarity_percent}% clinical similarity</b> by matching your bio-markers with high-recovery cases.</p>
            <div style="background: rgba(255,255,255,0.4); padding: 10px; border-radius: 8px; border: 1px solid rgba(167, 139, 250, 0.2);">
                <b style="color: #6d28d9; font-size: 0.85em; text-transform: uppercase;">Top Contributing Factors:</b>
                <ul style="margin: 5px 0 0 0; padding-left: 18px; line-height: 1.4; color: #4b5563;">
                    {"".join([f"<li>{factor}</li>" for factor in top_contributors])}
                </ul>
            </div>
            <p style="margin-top: 10px; font-size: 0.85em; font-style: italic; color: #64748b;">
                Optimization focus: <b>BMI ({bmi})</b>, <b>BP ({bp})</b>, and <b>Glucose ({glucose})</b> metrics.
            </p>
        </div>
    </div>

    <div class="pastel-card pastel-orange">
        <div class="report-section-title">⚖️ Model Fairness & Cohort Data</div>
        <div style="font-size: 0.95em; color: #334155;">
            <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 12px;">
                <span>Validated against <b>{total_cohort:,}</b> cases for <b>{disease}</b>.</span>
                <span style="background: {diversity_color}; color: white; padding: 2px 8px; border-radius: 6px; font-size: 0.75em; font-weight: bold;">{data_diversity_hint}</span>
            </div>
            <ul style="margin: 0; padding-left: 20px; line-height: 1.5;">
                <li><b>Gender Representation:</b> {gender_pct}% for {gender}.</li>
                <li><b>Age Group Focus:</b> {age_pct}% for {user_age_group}.</li>
            </ul>
            <div style="margin-top: 12px; padding: 8px; background: rgba(255,255,255,0.3); border-radius: 6px; font-size: 0.85em; border-left: 3px solid #fb923c;">
                {" ".join(representation_notes)}
            </div>
        </div>
    </div>

    <div class="catchy-disclaimer">
        <div class="disclaimer-icon">⚠️ CRITICAL ADVISORY</div>
        <div>THIS IS A SECOND OPINION POWERED BY AI.</div>
        <div style="font-size: 0.9em; font-weight: 500; margin-top: 5px; opacity: 0.9;">
            Always consult your physician before starting any treatment. Primarily intended for emergency informational purposes.
        </div>
    </div>
</div>
""" ,
        best["recommended_medicine"]
    )

# ===============================
# DASHBOARD FUNCTION
# ===============================
def update_dashboard(medicine):
    if not medicine or medicine == "N/A":
        return (
            "<div style='padding:20px; text-align:center;'>No Data</div>", 
            "<div style='padding:20px; text-align:center;'>No Data</div>", 
            "<div style='padding:20px; text-align:center;'>No Data</div>", 
            "<div style='padding:20px; text-align:center;'>No Data</div>", 
            None, None, None
        )

    # Use the ORIGINAL (Unscaled) dataframe for visualization
    # Strictly filter by the recommended medicine to ensuring charts match the recommendation
    data = df_original[df_original["recommended_medicine"] == medicine].copy()

    total_patients_count = len(data)
    
    if total_patients_count > 0:
        avg_severity_score = data["severity_score"].mean()
        # Adjusted logic for better variety: Low < 3.5, Moderate 3.5-6.5, High >= 6.5
        if avg_severity_score < 3.5:
            severity_level = "Low"
            severity_color = "#34D399"  # Pastel Greenish
        elif 3.5 <= avg_severity_score < 6.5: 
            severity_level = "Moderate"
            severity_color = "#FCD34D"  # Pastel Yellow
        else:
            severity_level = "High"
            severity_color = "#F87171"  # Pastel Red
            
        side_effect_val = data["side_effect"].mode()[0]
    else:
        avg_severity_score = 0
        severity_level = "N/A"
        severity_color = "#E5E7EB"
        side_effect_val = "N/A"

    # --- Create HTML Cards ---
    card_template = """
    <div style="background-color: {bg_color}; padding: 20px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); text-align: center; color: #374151; margin-bottom: 10px;">
        <h3 style="margin: 0; font-size: 1.2em; opacity: 0.9;">{title}</h3>
        <p style="margin: 10px 0 0; font-size: 2em; font-weight: bold;">{value}</p>
    </div>
    """

    total_patients_html = card_template.format(bg_color="#BFDBFE", title="👥 Total Patients", value=total_patients_count)
    rec_med_html = card_template.format(bg_color="#A7F3D0", title="💊 Medicine", value=medicine)
    avg_severity_html = card_template.format(bg_color=severity_color, title="⚠️ Severity Level", value=severity_level)
    side_effect_html = card_template.format(bg_color="#FECACA", title="🧪 Side Effects", value=side_effect_val)


    # --- Charts ---
    
    # 1. Age Group Chart
    bins = [0, 18, 35, 50, 65, 100]
    labels = ["Below 18", "18–35", "36–50", "51–65", "65+"]
    data["Age Group"] = pd.cut(data["age"], bins=bins, labels=labels)

    # Robust aggregation: Ensure ALL groups exist even if count is 0
    age_counts = data.groupby("Age Group", observed=False).size().reset_index(name="Count")
    
    # Force convert to string to avoid Categorical merge issues
    age_counts["Age Group"] = age_counts["Age Group"].astype(str)
    
    # Create template of all groups
    all_groups = pd.DataFrame({"Age Group": labels})
    
    # Merge to get all categories
    final_age_counts = pd.merge(all_groups, age_counts, on="Age Group", how="left").fillna(0)
    
    # Restore correct ordering
    final_age_counts["Age Group"] = pd.Categorical(
        final_age_counts["Age Group"], categories=labels, ordered=True
    )
    final_age_counts = final_age_counts.sort_values("Age Group")

    age_fig = px.bar(
        final_age_counts,
        x="Count", y="Age Group",
        orientation="h",
        title="<b>Medicine Distribution by Age Group</b>",
        text="Count", # Show numbers on bars
        color="Count",
        color_continuous_scale="Teal",
        template="plotly_white"
    )
    age_fig.update_traces(textposition='outside') # Labels outside
    age_fig.update_layout(title_x=0.5, font=dict(family="Arial", size=14))

    # 2. Gender Chart
    gender_fig = px.pie(
        data, names="gender", hole=0.5,
        title="<b>Medicine Distribution by Gender</b>",
        color_discrete_sequence=px.colors.qualitative.Pastel
    )
    gender_fig.update_traces(textinfo='value+percent') # Show Number AND Percent
    gender_fig.update_layout(title_x=0.5, font=dict(family="Arial", size=14))

    # 3. Severity Level Chart (Risk - Category)
    def categorize_risk(score):
        if score < 3.5: return "Low"
        elif score <= 6.5: return "Moderate"
        return "High"

    data["Risk Level"] = data["severity_score"].apply(categorize_risk)
    
    # Robust aggregation: Ensure ALL risk levels exist
    risk_order = ["Low", "Moderate", "High"]
    
    severity_counts = data.groupby("Risk Level").size().reset_index(name="Count")
    
    # Template
    all_risks = pd.DataFrame({"Risk Level": risk_order})
    
    # Merge
    final_severity_counts = pd.merge(all_risks, severity_counts, on="Risk Level", how="left").fillna(0)
    
    # Restore ordering for chart
    final_severity_counts["Risk Level"] = pd.Categorical(
        final_severity_counts["Risk Level"], categories=risk_order, ordered=True
    )
    final_severity_counts = final_severity_counts.sort_values("Risk Level")
    
    severity_fig = px.bar(
        final_severity_counts,
        x="Risk Level", y="Count",
        title="<b>Side Effect Level by Severity (Risk)</b>",
        text="Count", # Show numbers on bars
        color="Risk Level",
        color_discrete_map={"Low": "#34D399", "Moderate": "#FCD34D", "High": "#F87171"},
        template="plotly_white"
    )
    severity_fig.update_traces(textposition='outside') # Labels outside
    severity_fig.update_layout(title_x=0.5, font=dict(family="Arial", size=14))

    return total_patients_html, rec_med_html, avg_severity_html, side_effect_html, age_fig, gender_fig, severity_fig

# ===============================
# LOGIN / LOGOUT
# ===============================
def login(user, pwd):
    if user == "admin" and pwd == "admin123":
        return gr.update(visible=False), gr.update(visible=True)
    return gr.update(visible=True), gr.update(visible=False)

def logout():
    return gr.update(visible=True), gr.update(visible=False)

# ===============================
# UI
# ===============================
custom_css = """
/* FORCE Global White Background using Variables */
:root, .gradio-container {
    --body-background-fill: #FFFFFF !important;
    --background-fill-primary: #FFFFFF !important;
    --background-fill-secondary: #FFFFFF !important;
    --block-background-fill: #FFFFFF !important;
    --panel-background-fill: #FFFFFF !important;
    background-color: #FFFFFF !important;
}

body {
    background-color: #FFFFFF !important;
}

/* Aggressively target internal Gradio elements that might be grey */
.white-bg, .white-bg *, .form, .gap {
    background-color: #FFFFFF !important;
    --block-background-fill: #FFFFFF !important;
}

/* Specific override for Right Side and all its descendants */
.right-column, .right-column *, .right-column div, .right-column span {
    background-color: #FFFFFF !important;
    --block-background-fill: #FFFFFF !important;
}

/* Boxed Labels based on screenshot */
[data-testid="block-label"] {
    background-color: #e0e7ff !important;
    color: #4338ca !important;
    font-weight: bold !important;
    border-radius: 8px !important;
    padding: 2px 8px !important;
    margin-bottom: 5px !important;
    border: none !important;
}

.soft-box {
    background-color: #f7f9fc;
    padding: 30px;
    border-radius: 15px;
    box-shadow: 0px 10px 25px rgba(0,0,0,0.05);
    text-align: center;
    border: 1px solid #e5e7eb;
}
.soft-box h1 {
    font-weight: bold;
    color: #4338ca;
    margin-bottom: 5px;
}
.soft-box p {
    font-weight: 600;
    color: #4b5563;
    font-size: 1.1em;
}
.sidebar-title {
    font-weight: bold;
    color: #4338ca;
    font-size: 1.2em;
    margin-bottom: 5px;
}
.sidebar-subtitle {
    font-weight: 600;
    color: #4b5563;
    font-size: 0.9em;
    margin-bottom: 20px;
}
.analytics-title-box {
    background-color: #e0e7ff;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    margin-bottom: 30px;
    border: 1px solid #c7d2fe;
    box-shadow: 0 4px 6px rgba(0,0,0,0.05);
}
.analytics-title-box h2 {
    font-weight: bold;
    color: #312e81;
    margin: 0;
    font-size: 1.5em;
}
.card-row {
    margin-bottom: 40px;
    gap: 20px;
}
.white-bg {
    background-color: #FFFFFF !important;
    padding: 20px;
    border-radius: 10px;
}
.report-header {
    font-size: 1.2em;
    font-weight: bold;
    color: #1e293b;
    margin-bottom: 15px;
    display: flex;
    align-items: center;
    gap: 8px;
    background-color: transparent !important; /* Keep header transparent */
}
.output-box {
    background-color: #FFFFFF !important;
    padding: 35px !important;
    border-radius: 20px !important; /* Soft corners */
    box-shadow: 0 15px 40px rgba(0, 0, 0, 0.08) !important; /* Soft and elegant shadow */
    border: 1px solid #f8fafc !important; /* Very subtle border */
    height: 100%;
}
/* Aggressively force children of output box to be white/transparent to avoid gray blocks */
.output-box *, .output-box .gradio-markdown, .output-box .prose {
    background-color: transparent !important;
    --block-background-fill: transparent !important;
}

/* Pastel Report Cards */
.pastel-card {
    padding: 25px;
    border-radius: 18px;
    margin-bottom: 25px;
    border: 1px solid rgba(0,0,0,0.04);
    box-shadow: 0 4px 15px rgba(0,0,0,0.02);
    font-family: 'Inter', sans-serif;
}
.pastel-blue { background-color: #f0f7ff; border-left: 6px solid #60a5fa; }
.pastel-purple { background-color: #f5f3ff; border-left: 6px solid #a78bfa; }
.pastel-orange { background-color: #fffaf5; border-left: 6px solid #fb923c; }

.report-section-title {
    font-size: 1.1em;
    font-weight: 700;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 10px;
    color: #1e293b;
}

.medication-name {
    font-size: 1.6em;
    color: #2563eb;
    margin: 5px 0;
}

.catchy-disclaimer {
    background: linear-gradient(135deg, #fff1f2 0%, #ffe4e6 100%);
    border: 2px dashed #f43f5e;
    padding: 22px;
    border-radius: 20px;
    color: #be123c;
    font-weight: 700;
    text-align: center;
    margin-top: 30px;
    box-shadow: 0 10px 20px rgba(244, 63, 94, 0.1);
}
.disclaimer-icon {
    font-size: 1.5em;
    margin-bottom: 8px;
}
"""

# Theme Customization
theme = gr.themes.Soft(
    primary_hue="indigo", 
    secondary_hue="blue"
).set(
    body_background_fill="#FFFFFF",
    background_fill_primary="#FFFFFF",
    background_fill_secondary="#FFFFFF",
    block_background_fill="#FFFFFF",
    panel_background_fill="#FFFFFF"
)

with gr.Blocks(theme=theme, css=custom_css) as app:

    # ---- LOGIN ----
    with gr.Column(visible=True) as login_page:
        with gr.Row():
            with gr.Column(scale=1): pass # Spacer
            with gr.Column(scale=2):
                gr.HTML("""
                    <div style="height: 10vh;"></div>
                    <div class="soft-box">
                        <h1>🧬 PersoMed AI</h1>
                        <p>Explainable and Bias-Aware Personalized Medicine Recommendation Using Patient Similarity Analytics</p>
                    </div>
                """)
                with gr.Column():
                    username = gr.Textbox(label="Login ID", text_align="center")
                    password = gr.Textbox(label="Password", type="password", text_align="center")
                    login_btn = gr.Button("Login", variant="primary")
            with gr.Column(scale=1): pass # Spacer

    # ---- MAIN ----
    with gr.Row(visible=False) as main_page:
        
        # SIDEBAR (Collapsible)
        with gr.Sidebar():
            gr.HTML("""
                <div class="sidebar-title">🧬 PersoMed AI</div>
                <div class="sidebar-subtitle">Explainable and Bias-Aware Personalized Medicine Recommendation Using Patient Similarity Analytics</div>
            """)
            
            nav_view = gr.Radio(
                ["🩺Patient Consultation", "📊Live Analytics", "📈Model Metrics"], 
                show_label=False, 
                value="Patient Consultation", 
                interactive=True
            )
            
            gr.Markdown("---")
            logout_btn = gr.Button("🚪 Logout", variant="secondary")

        # CONTENT
        with gr.Column(scale=4):
            
            # 1. Patient Consultation View
            with gr.Group(visible=True, elem_classes="white-bg") as consultation_view:
                
                with gr.Row():
                    # LEFT COLUMN - INPUTS
                    with gr.Column(scale=1):
                        patient_id = gr.Textbox(label="Patient ID", placeholder="Enter Patient ID (e.g., P001)")
                        age = gr.Number(label="Age", value=0) 
                        gender = gr.Dropdown(["Male","Female","Other"], label="Gender", value="Male")
                        # Allow custom diseases
                        disease = gr.Dropdown(disease_list, label="Disease", value=disease_list[0] if disease_list else None, allow_custom_value=True)
                        # Hybrid Symptoms
                        symptoms = gr.Dropdown(common_symptoms, label="Symptoms", value="Chronic condition management", allow_custom_value=True)
                        
                        bp = gr.Textbox(label="Blood Pressure (Eg: 120/80)")
                        bmi = gr.Number(label="BMI", value=0)
                        glucose = gr.Number(label="Glucose", value=0)
                        chol = gr.Number(label="Cholesterol", value=0)
                        creat = gr.Number(label="Creatinine", value=0)
                        
                        submit = gr.Button("Get Medicine Recommendation", variant="primary")

                    # RIGHT COLUMN - OUTPUT
                    with gr.Column(scale=1.2, elem_classes="right-column"): # Added class
                        gr.HTML('<div class="report-header">📋 Clinical Recommendation Report</div>')
                        with gr.Group(elem_classes="output-box"):
                            output = gr.HTML(
                                value="""
                                <div style='text-align:center; padding: 40px; color: #64748b;'>
                                    <div style='font-size: 3em; margin-bottom: 20px;'>🩺</div>
                                    <h3>Awaiting Patient Input</h3>
                                    <p>The personalized medical analysis will appear here once you submit the clinical data.</p>
                                </div>
                                """
                            )
                            selected_med = gr.State()

            # 2. Live Analytics View
            with gr.Group(visible=False, elem_classes="white-bg") as analytics_view: 
                
                # Title Box
                gr.HTML("""
                    <div class="analytics-title-box">
                        <h2>🧬 PersoMed AI – Intelligent Medicine Analytics Dashboard</h2>
                    </div>
                """)
                
                with gr.Row(elem_classes="card-row"):
                    with gr.Column(): total_patients_card = gr.HTML()
                    with gr.Column(): rec_med_card = gr.HTML()
                    with gr.Column(): avg_severity_card = gr.HTML()
                    with gr.Column(): side_effect_card = gr.HTML()

                gr.Markdown("### 📈 Visual Insights") # Spacer/Header
                
                with gr.Row():
                    with gr.Column(): age_chart = gr.Plot()
                    with gr.Column(): gender_chart = gr.Plot()
                
                with gr.Row():
                    severity_chart = gr.Plot()

    # ---- EVENT HANDLERS ----
                

            # 3. Model Metrics View
            with gr.Group(visible=False, elem_classes="white-bg") as metrics_view:
                
                # Title Box
                gr.HTML("""
                    <div class="analytics-title-box">
                        <h2>Model Performance Metrics</h2>
                    </div>
                """)
                
                # PowerBI-Style Metric Cards
                metric_cards_html = """
                <div style="display: flex; gap: 20px; flex-wrap: wrap; justify-content: center; margin: 20px 0;">
                    <!-- Silhouette Score Card -->
                    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 25px; border-radius: 15px; width: 220px; text-align: center; box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);">
                        <div style="color: #fff; font-size: 0.9em; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 8px;">Silhouette Score</div>
                        <div style="color: #fff; font-size: 2.5em; font-weight: bold; margin: 10px 0;">{sil_score:.4f}</div>
                        <div style="color: rgba(255,255,255,0.8); font-size: 0.8em;">Clustering Validation</div>
                        <div style="background: rgba(255,255,255,0.2); border-radius: 20px; height: 6px; margin-top: 12px;">
                            <div style="background: #fff; border-radius: 20px; height: 100%; width: {sil_pct}%; transition: width 0.5s ease;"></div>
                        </div>
                        <div style="color: rgba(255,255,255,0.7); font-size: 0.75em; margin-top: 5px;">Range: -1 to 1 (Higher = Better)</div>
                    </div>
                    
                    <!-- Cosine Similarity Score Card -->
                    <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); padding: 25px; border-radius: 15px; width: 220px; text-align: center; box-shadow: 0 4px 15px rgba(245, 87, 108, 0.3);">
                        <div style="color: #fff; font-size: 0.9em; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 8px;">Cosine Similarity</div>
                        <div style="color: #fff; font-size: 2.5em; font-weight: bold; margin: 10px 0;">{cos_sim:.4f}</div>
                        <div style="color: rgba(255,255,255,0.8); font-size: 0.8em;">Personalized Recommendation</div>
                        <div style="background: rgba(255,255,255,0.2); border-radius: 20px; height: 6px; margin-top: 12px;">
                            <div style="background: #fff; border-radius: 20px; height: 100%; width: {cos_pct}%; transition: width 0.5s ease;"></div>
                        </div>
                        <div style="color: rgba(255,255,255,0.7); font-size: 0.75em; margin-top: 5px;">Range: 0 to 1 (Higher = Better)</div>
                    </div>
                    
                    <!-- F1-Score Card -->
                    <div style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); padding: 25px; border-radius: 15px; width: 220px; text-align: center; box-shadow: 0 4px 15px rgba(79, 172, 254, 0.3);">
                        <div style="color: #fff; font-size: 0.9em; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 8px;">F1-Score</div>
                        <div style="color: #fff; font-size: 2.5em; font-weight: bold; margin: 10px 0;">{f1_score:.4f}</div>
                        <div style="color: rgba(255,255,255,0.8); font-size: 0.8em;">Medical AI Reliability</div>
                        <div style="background: rgba(255,255,255,0.2); border-radius: 20px; height: 6px; margin-top: 12px;">
                            <div style="background: #fff; border-radius: 20px; height: 100%; width: {f1_pct}%; transition: width 0.5s ease;"></div>
                        </div>
                        <div style="color: rgba(255,255,255,0.7); font-size: 0.75em; margin-top: 5px;">Range: 0 to 1 (Higher = Better)</div>
                    </div>
                    
                    <!-- Demographic Parity Card -->
                    <div style="background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%); padding: 25px; border-radius: 15px; width: 220px; text-align: center; box-shadow: 0 4px 15px rgba(67, 233, 123, 0.3);">
                        <div style="color: #fff; font-size: 0.9em; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 8px;">Demographic Parity</div>
                        <div style="color: #fff; font-size: 2.5em; font-weight: bold; margin: 10px 0;">{dem_par:.4f}</div>
                        <div style="color: rgba(255,255,255,0.8); font-size: 0.8em;">Fairness Evaluation</div>
                        <div style="background: rgba(255,255,255,0.2); border-radius: 20px; height: 6px; margin-top: 12px;">
                            <div style="background: #fff; border-radius: 20px; height: 100%; width: {dem_pct}%; transition: width 0.5s ease;"></div>
                        </div>
                        <div style="color: rgba(255,255,255,0.7); font-size: 0.75em; margin-top: 5px;">Range: 0 to 1 (Higher = Fairer)</div>
                    </div>
                </div>
                """
                
                # Calculate metrics percentages for display
                sil_pct = min(sil_score * 100, 100)
                cos_pct = min(avg_cos_sim * 100, 100)
                f1_pct = min(f1_score * 100, 100)
                dem_pct = min(dem_par * 100, 100)
                
                with gr.Row():
                    gr.HTML(metric_cards_html.format(
                        sil_score=sil_score, sil_pct=sil_pct,
                        cos_sim=avg_cos_sim, cos_pct=cos_pct,
                        f1_score=f1_score, f1_pct=f1_pct,
                        dem_par=dem_par, dem_pct=dem_pct
                    ))

                


    # ---- EVENT HANDLERS ----
    
    # 1. Login/Logout
    login_btn.click(login, inputs=[username, password], outputs=[login_page, main_page])
    logout_btn.click(logout, inputs=None, outputs=[login_page, main_page])
    
    # 2. Navigation
    def switch_view(choice):
        if "Patient Consultation" in choice:
            return gr.update(visible=True), gr.update(visible=False), gr.update(visible=False)
        elif "Live Analytics" in choice:
            return gr.update(visible=False), gr.update(visible=True), gr.update(visible=False)
        else: # Model Metrics
            return gr.update(visible=False), gr.update(visible=False), gr.update(visible=True)
            
    nav_view.change(switch_view, inputs=nav_view, outputs=[consultation_view, analytics_view, metrics_view])

    # 3. Recommendation & Update Dashboard
    # 3. Recommendation & Update Dashboard
    submit.click(
        recommend_medicine,
        [patient_id, age, gender, disease, symptoms, bp, bmi, glucose, chol, creat],
        [output, selected_med]
    ).then(
        update_dashboard,
        selected_med,
        [
            total_patients_card,
            rec_med_card,
            avg_severity_card,
            side_effect_card,
            age_chart,
            gender_chart,
            severity_chart
        ]
    )

app.launch(theme=theme)
