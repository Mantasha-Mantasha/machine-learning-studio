"""k-means clustering with scaling and silhouette evaluation."""
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

data = load_wine()
X, y = data.data, data.target
X_scaled = StandardScaler().fit_transform(X)
for k in (2, 3, 4, 5):
    model = KMeans(n_clusters=k, n_init=20, random_state=42).fit(X_scaled)
    print(f"k={k}: inertia={model.inertia_:.2f}, silhouette={silhouette_score(X_scaled, model.labels_):.3f}")
    if k == 3:
        print("ARI against known labels (external reference only):", round(adjusted_rand_score(y, model.labels_), 3))
