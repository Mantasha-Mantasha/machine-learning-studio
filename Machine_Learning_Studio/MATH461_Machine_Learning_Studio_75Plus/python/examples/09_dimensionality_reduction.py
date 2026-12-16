"""Compare PCA with MDS, Isomap and LLE on the Wine dataset."""
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import MDS, Isomap, LocallyLinearEmbedding, trustworthiness

X, y = load_wine(return_X_y=True)
X_scaled = StandardScaler().fit_transform(X)
methods = [
    ("PCA", PCA(n_components=2, random_state=42)),
    ("MDS", MDS(n_components=2, random_state=42, normalized_stress="auto", n_init=1, max_iter=100, init="random")),
    ("Isomap", Isomap(n_neighbors=8, n_components=2)),
    ("LLE", LocallyLinearEmbedding(n_neighbors=8, n_components=2, random_state=42)),
]
for name, model in methods:
    embedding = model.fit_transform(X_scaled)
    print(name, "embedding shape:", embedding.shape,
          "trustworthiness:", round(trustworthiness(X_scaled, embedding, n_neighbors=5), 4))
