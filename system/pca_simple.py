import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Example dataset (4 samples, 3 features)
X = np.array([[2.5, 2.4, 1.2],
              [0.5, 0.7, 0.9],
              [2.2, 2.9, 1.7],
              [1.9, 2.2, 1.5]])

# Step 1: Standardize (zero mean)
X_meaned = X - np.mean(X, axis=0)

# Step 2: Covariance matrix
cov_matrix = np.cov(X_meaned, rowvar=False)

# Step 3: Eigenvalues & Eigenvectors
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

# Step 4: Sort by eigenvalues (descending)
sorted_idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[sorted_idx]
eigenvectors = eigenvectors[:, sorted_idx]

# Step 5: Select top k eigenvectors (k=2)
k = 2
eigenvectors_subset = eigenvectors[:, :k]

# Step 6: Transform data (dimensionality reduction)
X_reduced = np.dot(X_meaned, eigenvectors_subset)



print("Original shape:", X.shape)
print("Reduced shape:", X_reduced.shape)
print("Reduced Data:\n", X_reduced)

# --- Visualization ---

# 3D plot of original data
fig = plt.figure(figsize=(12,5))

ax = fig.add_subplot(121, projection='3d')
ax.scatter(X_meaned[:,0], X_meaned[:,1], X_meaned[:,2], c='blue', s=50)
ax.set_title("Original 3D Data (mean-centered)")
ax.set_xlabel("X1")
ax.set_ylabel("X2")
ax.set_zlabel("X3")

# 2D plot of reduced data
ax2 = fig.add_subplot(122)
ax2.scatter(X_reduced[:,0], X_reduced[:,1], c='red', s=50)
ax2.set_title("Reduced 2D Data after PCA")
ax2.set_xlabel("PC1")
ax2.set_ylabel("PC2")

plt.show()

