Overview

This project performs customer segmentation using the K-Means clustering algorithm based on two key features:

Annual Income (k$)

Spending Score (1–100)

The goal is to group customers into 5 distinct clusters to help businesses identify different spending behaviors.

 1. Model Training Script – train_customer_model.py

Steps Performed:

Simulate Data:
Generated 200 random customer records with Annual Income (15–140 k$) and Spending Score (1–100).

Train Model:
Trained a K-Means model with k = 5 clusters.

Save Outputs:

Trained model → customer_kmeans_model_yourname.pkl

Metadata (feature names + cluster centers) → customer_metadata.pkl

Key Libraries:
numpy, pandas, pickle, sklearn.cluster.KMeans

 2. Streamlit Application – ml_app.py

Purpose:
To interactively predict which customer cluster a new input belongs to, and visualize it on a scatter plot.

App Features:

Two sidebar sliders:

Annual Income (k$)

Spending Score (1–100)

Predicts Cluster ID using the trained model.

Displays:

Cluster ID (via st.metric)

Scatter plot showing:

Colored customer groups

Cluster centers (black X markers)

User input (yellow ⭐ marker)

Key Libraries:
streamlit, pickle, numpy, matplotlib.pyplot

 3.  Run (in VS Code)

Install required libraries:

pip install numpy pandas scikit-learn streamlit matplotlib


Train the model:

python train_customer_model.py


Run the app:

streamlit run ml_app.py


Open in browser:
http://localhost:8501

📊 4. Output Description

When you move the sliders:

The app predicts a cluster ID (0–4).

The scatter plot shows:

Existing customers (colored points)

Cluster centers (black X)

Your input point (yellow ⭐)

Title dynamically updates to show “Your Cluster: n”.