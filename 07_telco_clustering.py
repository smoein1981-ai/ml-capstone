
# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# Create directories
data_dir = Path("data/telco_churn/processed")
figures_dir = Path("figures")

data_dir.mkdir(parents=True, exist_ok=True)
figures_dir.mkdir(parents=True, exist_ok=True)


# 1. Load original dataset
df = pd.read_csv(
    r"data/telco_churn/Telco-Customer-Churn.csv"
)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Fill missing values
df["TotalCharges"] = df["TotalCharges"].fillna(0)


# 2. Select active customers
active_customers = df[
    df["Churn"] == "No"
].copy()

features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

X = active_customers[features]

active_customers[
    ["customerID"] + features
].to_csv(
    data_dir / "active_customers.csv",
    index=False
)

print("Active Customers Dataset")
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

X_scaled_df.to_csv(
    data_dir / "active_customers_scaled.csv",
    index=False
)

print("\nData Standardization Completed")
print("Scaled Data Shape:", X_scaled.shape)


# 4. Find the optimal number of clusters
inertia_values = []
silhouette_values = []
k_values = range(2, 11)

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
        X_scaled, labels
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
    list(k_values),
    inertia_values,
    marker="o"
)

plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(list(k_values))
plt.grid(alpha=0.3)

plt.savefig(
    figures_dir / "kmeans_elbow.png"
)

plt.show()


# 6. Plot Silhouette Score
plt.figure(figsize=(8, 5))

plt.plot(
    list(k_values),
    silhouette_values,
    marker="o"
)

plt.title("Silhouette Score")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.xticks(list(k_values))
plt.grid(alpha=0.3)

plt.savefig(
    figures_dir / "kmeans_silhouette.png"
)

plt.show()


best_k = list(k_values)[
    silhouette_values.index(max(silhouette_values))
]

print("\nBest K based on Silhouette Score:", best_k)


# 7. Apply K-Means with 3 clusters
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

active_customers["Cluster"] = clusters

active_customers.to_csv(
    data_dir / "active_customers_clusters.csv",
    index=False
)

print("\nK-Means Clustering Results")
print("--------------------------")

print("\nNumber of customers in each cluster:")
print(
    active_customers["Cluster"].value_counts().sort_index()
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

summary.to_csv(
    data_dir / "cluster_summary.csv"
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
    figures_dir / "customer_clusters.png"
)

plt.show()


# 10. Finish
print("\nAll clustering steps completed successfully!")
print("Clustering results and figures saved successfully!")
