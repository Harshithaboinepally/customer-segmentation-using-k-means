# ml_app.py
import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt
import os

# --- 1. Load resources (cached) ---
@st.cache_resource
def load_resources(model_file, metadata_file):
    try:
        if not os.path.exists(model_file) or not os.path.exists(metadata_file):
            st.error("❌ Model or metadata not found. Run train_customer_model.py first.")
            return None, None
        with open(model_file, "rb") as f:
            model = pickle.load(f)
        with open(metadata_file, "rb") as f:
            metadata = pickle.load(f)
        return model, metadata
    except Exception as e:
        st.error(f"Error loading resources: {e}")
        return None, None


MODEL_FILE = "customer_kmeans_model_yourname.pkl"
METADATA_FILE = "customer_metadata.pkl"
model, metadata = load_resources(MODEL_FILE, METADATA_FILE)

# --- 2. UI ---
st.title("🛍️ Customer Segmentation using K-Means")
st.markdown("Predict which **customer cluster** a person belongs to based on income and spending score.")

if model is not None:
    FEATURE_NAMES = metadata["feature_names"]
    centers = np.array(metadata["cluster_centers"])

    # --- 3. Sidebar Inputs ---
    st.sidebar.header("Customer Details")
    income = st.sidebar.slider(FEATURE_NAMES[0], 15, 140, 60)
    score = st.sidebar.slider(FEATURE_NAMES[1], 1, 100, 50)

    # --- 4. Generate Simulated Data (same scale as training) ---
    np.random.seed(42)
    annual_income = np.random.randint(15, 140, 200)
    spending_score = np.random.randint(1, 101, 200)
    X = np.column_stack((annual_income, spending_score))
    labels = model.predict(X)

    # --- 5. Prediction ---
    user_input = np.array([[income, score]])
    cluster_id = int(model.predict(user_input)[0])
    st.metric("Predicted Cluster ID", cluster_id)

    # --- 6. Visualization ---
    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(
        X[:, 0], X[:, 1],
        c=labels, cmap="viridis", alpha=0.6, s=60, label="Existing Customers"
    )

    # Plot cluster centers
    ax.scatter(
        centers[:, 0], centers[:, 1],
        s=200, c="black", marker="X", label="Cluster Centers"
    )

    # Highlight user input
    ax.scatter(
        income, score,
        s=300, c="yellow", edgecolor="black", marker="*", label="You"
    )

    ax.set_xlabel(FEATURE_NAMES[0])
    ax.set_ylabel(FEATURE_NAMES[1])
    ax.set_title(f"Customer Segments (K=5) — Your Cluster: {cluster_id}")
    ax.legend()
    st.pyplot(fig)

else:
    st.warning("Model not loaded. Please train it first.")
