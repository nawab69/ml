"""
LDA Dimensionality Reduction — Step-by-Step (from scratch, NumPy only)

What this script does:
1) Builds the within-class scatter (SW) and between-class scatter (SB).
2) Regularizes SW to avoid singular-matrix errors on small/collinear data.
3) Solves the generalized eigenproblem SW^{-1} SB w = λ w (via a safe 'solve').
4) Sorts eigenvectors by eigenvalues (largest first) and picks top k.
5) Projects the data to k-dimensional LDA space (binary -> k=1).
6) Plots original 2D data vs. 1D LDA projection.

Note:
- Max useful LDA components = (#classes - 1).
- For binary classification, k = 1.
"""

import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# 0) Toy dataset (2 classes, 2D)
# -------------------------------
# You can replace X, y with your own data.
X = np.array([
    [2, 3],
    [3, 4],
    [4, 5],
    [5, 6],   # class 0
    [7, 8],
    [8, 9],
    [9, 10],
    [10, 11]  # class 1
], dtype=float)

# Class labels: first four points -> class 0, next four -> class 1
y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=int)

# -------------------------------
# 1) Basic stats
# -------------------------------
classes = np.unique(y)             # unique class values (e.g., [0, 1])
n_features = X.shape[1]            # number of features (2 in this toy example)
mu = X.mean(axis=0)                # global mean of the whole dataset (shape: (n_features,))

# -----------------------------------------
# 2) Build Within-class (SW) and Between-class (SB) scatter matrices
# -----------------------------------------
# SW measures how tightly points in the *same class* cluster around their class mean.
# SB measures how far the *class means* are from the global mean (weighted by class size).
SW = np.zeros((n_features, n_features))  # initialize SW
SB = np.zeros((n_features, n_features))  # initialize SB

for c in classes:
    # All samples belonging to class c
    Xc = X[y == c]                 # shape: (n_c, n_features)
    mu_c = Xc.mean(axis=0)         # class-mean (shape: (n_features,))

    # Within-class scatter contribution:
    # sum over i in class c of (x_i - mu_c)(x_i - mu_c)^T
    XC_centered = Xc - mu_c
    SW += XC_centered.T @ XC_centered

    # Between-class scatter contribution:
    # n_c * (mu_c - mu)(mu_c - mu)^T
    n_c = Xc.shape[0]
    mean_diff = (mu_c - mu).reshape(-1, 1)  # column vector
    SB += n_c * (mean_diff @ mean_diff.T)

# -----------------------------------------
# 3) Regularize SW to avoid singularity and solve generalized eigenproblem
# -----------------------------------------
# Reason: On small or collinear datasets, SW can be singular (non-invertible).
# Fix: add a tiny value (eps) on SW's diagonal -> "ridge regularization".
eps = 1e-6
SW_reg = SW + eps * np.eye(n_features)

# We need to solve:  SW * w = SB * w / λ  ->  (SW^{-1} SB) w = λ w
# Using 'solve' is numerically safer than forming SW^{-1} explicitly.
# M = SW^{-1} SB
M = np.linalg.solve(SW_reg, SB)

# -----------------------------------------
# 4) Eigen-decomposition
# -----------------------------------------
# We find eigenvalues/eigenvectors of M.
# Note: M might not be perfectly symmetric numerically; use eig (not eigh).
eigvals, eigvecs = np.linalg.eig(M)

# Sort by descending eigenvalue (largest = most discriminative direction)
idx = np.argsort(eigvals.real)[::-1]
eigvals = eigvals[idx].real
eigvecs = eigvecs[:, idx].real

# -----------------------------------------
# 5) Choose number of components (k) and project data
# -----------------------------------------
# For C classes, we can take at most (C - 1) components.
C = len(classes)
k = min(C - 1, n_features)  # for binary, k = 1
W = eigvecs[:, :k]          # projection matrix (n_features x k)

# Project original data to LDA space: Z = X W
# (You can subtract the global mean first; with SB/SW formulation it is common to use raw X.)
Z = X @ W                   # shape: (n_samples, k)

# -----------------------------------------
# 6) Inspect results
# -----------------------------------------
print("Global mean (mu):", mu)
print("SW (within-class scatter):\n", SW)
print("SB (between-class scatter):\n", SB)
print("\nEigenvalues (sorted, largest first):\n", eigvals)
print("\nProjection matrix W (columns are LDA directions):\n", W)
print("\nProjected data Z (first 5 rows):\n", Z[:5])

# -----------------------------------------
# 7) Plot: Original 2D vs. 1D LDA projection
# -----------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# Left: original 2D points colored by class
for c in classes:
    axes[0].scatter(X[y == c, 0], X[y == c, 1], label=f"Class {c}")
axes[0].set_title("Original 2D Data")
axes[0].set_xlabel("x1")
axes[0].set_ylabel("x2")
axes[0].legend()

# Right: 1D projection (points on a line y=0)
if k == 1:
    for c in classes:
        axes[1].scatter(Z[y == c, 0], np.zeros((y == c).sum()), label=f"Class {c}")
    axes[1].set_title("LDA 1D Projection (k=1)")
    axes[1].set_xlabel("LD1")
    axes[1].set_yticks([])
else:
    # If you have 3+ classes, k could be 2; then show 2D LDA space
    for c in classes:
        axes[1].scatter(Z[y == c, 0], Z[y == c, 1], label=f"Class {c}")
    axes[1].set_title(f"LDA {k}D Projection")
    axes[1].set_xlabel("LD1")
    axes[1].set_ylabel("LD2")
    axes[1].legend()

plt.tight_layout()
plt.show()
