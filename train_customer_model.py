# train_customer_model.py
import numpy as np
import pandas as pd
import pickle
from sklearn.cluster import KMeans

# --- 1. Simulate Data (200 customers) ---
np.random.seed(42)
annual_income = np.random.randint(15, 140, 200)  # k$
spending_score = np.random.randint(1, 101, 200)
X = np.column_stack((annual_income, spending_score))

# --- 2. Train K-Means (k=5) ---
kmeans = KMeans(n_clusters=5, random_state=42)
kmeans.fit(X)

# --- 3. Save Model ---
model_file = "customer_kmeans_model_yourname.pkl"
with open(model_file, "wb") as f:
    pickle.dump(kmeans, f)
print(f" Model saved as {model_file}")

# --- 4. Save Metadata (feature names + centers) ---
metadata = {
    "feature_names": ["Annual Income (k$)", "Spending Score (1-100)"],
    "cluster_centers": kmeans.cluster_centers_.tolist()
}
with open("customer_metadata.pkl", "wb") as f:
    pickle.dump(metadata, f)
print(" Metadata saved as customer_metadata.pkl")
