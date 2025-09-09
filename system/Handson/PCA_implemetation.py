import torch
import matplotlib.pyplot as plt
from sklearn import datasets

class PCA:
    def __init__(self, n_components):
        self.n_components=n_components
        self.components=None
        self.mean=None
        pass

    def fit(self, X):
        if not isinstance(X, torch.Tensor):
            X=torch.tensor(X, dtype=torch.float32)
        
        self.mean=torch.mean(X, dim=0)
        X_center=X-self.mean

        cov_matrix=(X_center.T@X_center)/(X_center.shape[0]-1)

        eigenval, eigenvec=torch.linalg.eigh(cov_matrix)

        idx=torch.argsort(eigenval, descending=True)
        self.components=eigenvec[:, idx[:self.n_components]]

    def transform(self, X):
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float32)

        X_centered = X - self.mean
        return X_centered @ self.components


if __name__ == "__main__":
    # Load dataset
    data = datasets.load_iris()
    X = data.data
    Y = data.target

    # Run PCA
    pca = PCA(n_components=2)  # Project to 2D for visualization
    pca.fit(X)
    X_projected = pca.transform(X)

     # Plot original (first 2 features) and PCA projected data
    plt.figure(figsize=(12, 5))

    # Original data (first two features)
    plt.subplot(1, 2, 1)
    plt.scatter(X[:, 0], X[:, 1], c=Y, edgecolors="none", alpha=0.8,
                cmap=plt.cm.get_cmap("viridis", 3))
    plt.xlabel("Sepal length")
    plt.ylabel("Sepal width")
    plt.title("Original Data (First 2 Features)")
    plt.colorbar()

    # PCA projected data
    plt.subplot(1, 2, 2)
    plt.scatter(X_projected[:, 0], X_projected[:, 1], c=Y, edgecolors="none", alpha=0.8,
                cmap=plt.cm.get_cmap("viridis", 3))
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title("PCA Projected Data (2D)")
    plt.colorbar()

    plt.tight_layout()
    plt.show()
