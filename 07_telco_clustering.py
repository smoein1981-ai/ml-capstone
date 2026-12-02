
# ==========================================
# Telco Customer Churn - K-Means Clustering
# ==========================================

# Import libraries
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# Define project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "telco_churn" / "Telco-Customer-Churn.csv"
DATA_DIR = BASE_DIR / "data" / "telco_churn" / "processed"
FIGURES_DIR = BASE_DIR / "figures"

# Create output directories
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# 1. Load original dataset
df = pd.read_csv(DATA_PATH)

print("Original Dataset Shape:", df.shape)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Fill missing values
df["TotalCharges"] = df["TotalCharges"].fillna(0)


# 2. Select active customers
active_customers = df[
    df["Churn"] == "No"
].copy()

# Define clustering features
features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

X = active_customers[features]

# Check active customers
if active_customers.empty:
    raise ValueError("No active customers found!")

if X.isnull().sum().sum() > 0:
    raise ValueError("Clustering data contains missing values!")

# Save active customers dataset
active_customers[
    ["customerID"] + features
].to_csv(
    DATA_DIR / "active_customers.csv",
    index=False
)

print("\nActive Customers Dataset")
print("------------------------")
print("Number of active customers:", len(active_customers))
print("Number of features:", len(features))
print("Dataset Shape:", X.shape)


# 3. Standardize data
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

X_scaled_df = pd.DataFrame(
    X_scaled,
    columns=features
)

# Save standardized data
X_scaled_df.to_csv(
    DATA_DIR / "active_customers_scaled.csv",
    index=False
)

print("\nData Standardization Completed")
print("Scaled Data Shape:", X_scaled.shape)


# 4. Find the optimal number of clusters
inertia_values = []
silhouette_values = []

k_values = list(range(2, 11))

print("\nElbow and Silhouette Results")
print("----------------------------")

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    inertia_values.append(model.inertia_)

    score = silhouette_score(
        X_scaled,
        labels
    )

    silhouette_values.append(score)

    print(
        "K =", k,
        "| Inertia =", round(model.inertia_, 2),
        "| Silhouette =", round(score, 4)
    )


# 5. Plot Elbow Method
plt.figure(figsize=(8, 5))

plt.plot(
    k_values,
    inertia_values,
    marker="o"
)

plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(k_values)
plt.grid(alpha=0.3)

plt.savefig(
    FIGURES_DIR / "kmeans_elbow.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# 6. Plot Silhouette Score
plt.figure(figsize=(8, 5))

plt.plot(
    k_values,
    silhouette_values,
    marker="o"
)

plt.title("Silhouette Score")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.xticks(k_values)
plt.grid(alpha=0.3)

plt.savefig(
    FIGURES_DIR / "kmeans_silhouette.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# Select the best K based on Silhouette Score
best_k = k_values[
    silhouette_values.index(max(silhouette_values))
]

best_silhouette = max(silhouette_values)

print("\nOptimal Clustering Results")
print("--------------------------")
print("Best K:", best_k)
print("Best Silhouette Score:", round(best_silhouette, 4))


# 7. Apply final K-Means model
kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

active_customers["Cluster"] = clusters

# Save clustering results
active_customers.to_csv(
    DATA_DIR / "active_customers_clusters.csv",
    index=False
)


# Display clustering results
print("\nK-Means Clustering Results")
print("--------------------------")

print("\nNumber of customers in each cluster:")

print(
    active_customers["Cluster"]
    .value_counts()
    .sort_index()
)


# 8. Analyze clusters
summary = active_customers.groupby("Cluster").agg(
    Customer_Count=("customerID", "count"),
    Average_Tenure=("tenure", "mean"),
    Average_Monthly_Charges=("MonthlyCharges", "mean"),
    Average_Total_Charges=("TotalCharges", "mean"),
    Senior_Citizens=("SeniorCitizen", "sum")
)

summary["Senior_Citizen_Percentage"] = (
    summary["Senior_Citizens"] /
    summary["Customer_Count"] * 100
)

print("\nCluster Average Values:")
print(summary.round(2))

# Save cluster summary
summary.to_csv(
    DATA_DIR / "cluster_summary.csv"
)


# 9. Visualize customer clusters
plt.figure(figsize=(9, 6))

for cluster in sorted(active_customers["Cluster"].unique()):

    cluster_data = active_customers[
        active_customers["Cluster"] == cluster
    ]

    plt.scatter(
        cluster_data["tenure"],
        cluster_data["MonthlyCharges"],
        label=f"Cluster {cluster}",
        alpha=0.6
    )

plt.title("Customer Clusters")
plt.xlabel("Tenure (Months)")
plt.ylabel("Monthly Charges")
plt.legend()
plt.grid(alpha=0.3)

plt.savefig(
    FIGURES_DIR / "customer_clusters.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# 10. Finish
print("\nAll clustering steps completed successfully!")
print("Clustering results and figures saved successfully!")
