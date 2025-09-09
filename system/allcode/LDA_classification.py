"""
LDA pipeline with a MANUALLY created dataset:
- Create synthetic 3-class data in 4D
- LDA -> reduce to 2D (since C-1 = 2)
- Map features to LDA space
- Train classifier on reduced features
- Plot the LDA embedding
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ----------------------------------------------------
# 0) Make a manual synthetic dataset (3 classes, 4D)
# ----------------------------------------------------
# Create synthetic dataset
X, y = make_classification(
    n_samples=150,        # total samples
    n_features=4,         # features (original dimension)
    n_informative=3,      # useful features
    n_redundant=0,        # no redundant features
    n_classes=3,          # number of classes
    n_clusters_per_class=1,
    random_state=42
)

print("X shape:", X.shape)  # (150, 4)
print("y shape:", y.shape)  # (150,)

# Quick check: plot first 2 features
plt.scatter(X[:,0], X[:,1], c=y, cmap="viridis")
plt.title("Synthetic Dataset (first 2 features)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()

classes = np.unique(y)
n_features = X.shape[1]
C = len(classes)

# --------------------------------------------
# 1) LDA: build SW (within) and SB (between)
# --------------------------------------------
mu = X.mean(axis=0)                         # global mean
SW = np.zeros((n_features, n_features))
SB = np.zeros((n_features, n_features))

for c in classes:
    Xc = X[y == c]
    mu_c = Xc.mean(axis=0)
    # Within-class scatter
    Xc_centered = Xc - mu_c
    SW += Xc_centered.T @ Xc_centered
    # Between-class scatter
    n_c = Xc.shape[0]
    diff = (mu_c - mu).reshape(-1, 1)
    SB += n_c * (diff @ diff.T)

# --------------------------------------------
# 2) Solve generalized eigenproblem safely
#    SW^{-1} SB w = lambda w
# --------------------------------------------
eps = 1e-6
SW_reg = SW + eps * np.eye(n_features)
M = np.linalg.solve(SW_reg, SB)
eigvals, eigvecs = np.linalg.eig(M)

# Sort by descending eigenvalue
idx = np.argsort(eigvals.real)[::-1]
eigvals = eigvals[idx].real
eigvecs = eigvecs[:, idx].real

# Keep top k = C-1 = 2 components
k = min(C - 1, n_features)
W = eigvecs[:, :k]                           # (4, 2)

# --------------------------------------------
# 3) Feature mapping: project to LDA space
# --------------------------------------------
X_lda = X @ W                                # (n_samples, 2)

# --------------------------------------------
# 4) Classification on reduced features
# --------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_lda, y, test_size=0.3, random_state=42, stratify=y
)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("Top eigenvalues (discriminative power):", eigvals[:k])
print("Projection matrix W (columns are LDA directions):\n", W)
print("Test accuracy (LogReg on LDA features):", acc)

# # Optional: try k-NN instead of Logistic Regression
# from sklearn.neighbors import KNeighborsClassifier
# knn = KNeighborsClassifier(n_neighbors=5)
# knn.fit(X_train, y_train)
# print("k-NN (k=5) accuracy:", accuracy_score(y_test, knn.predict(X_test)))

# --------------------------------------------
# 5) Visualization of LDA features (2D)
# --------------------------------------------
plt.figure(figsize=(6,5))
for c in classes:
    plt.scatter(X_lda[y==c, 0], X_lda[y==c, 1], label=f"Class {c}", alpha=0.8)
plt.title("Manual dataset mapped into LDA space (2D)")
plt.xlabel("LD1")
plt.ylabel("LD2")
plt.legend()
plt.tight_layout()
plt.show()
