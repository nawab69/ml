"""
LDA (from scratch, NumPy) + threshold-based classification (binary) with plots.

What this script does:
1) Builds within-class (SW) and between-class (SB) scatter matrices.
2) Regularizes SW to avoid singular-matrix issues.
3) Solves the generalized eigenproblem: (SW^{-1} SB) w = λ w.
4) Sorts eigenpairs, picks top k (k = C-1; for binary C=2 -> k=1).
5) Projects data to LDA space: Z = X @ W.
6) Chooses a threshold between class means in LDA space and classifies.
7) Prints metrics and plots original 2D vs 1D LDA with threshold.

Note:
- For binary classification, k=1 and thresholding is straightforward.
- For >2 classes, you'd typically classify by nearest class mean in LDA space.
"""

import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# 0) Toy dataset (2 classes, 2D)
# -------------------------------
# Replace X, y with your own data if you like.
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

y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=int)

# -------------------------------
# 1) Basic stats
# -------------------------------
classes = np.unique(y)             # e.g., [0, 1]
n_features = X.shape[1]            # number of features
mu = X.mean(axis=0)                # global mean (shape: (n_features,))

# -----------------------------------------
# 2) Build SW (within-class) and SB (between-class)
# -----------------------------------------
SW = np.zeros((n_features, n_features), dtype=float)
SB = np.zeros((n_features, n_features), dtype=float)

for c in classes:
    Xc = X[y == c]                 # samples in class c
    mu_c = Xc.mean(axis=0)         # class mean
    # Within-class scatter: sum (x - mu_c)(x - mu_c)^T
    Xc_centered = Xc - mu_c
    SW += Xc_centered.T @ Xc_centered
    # Between-class scatter: n_c (mu_c - mu)(mu_c - mu)^T
    n_c = Xc.shape[0]
    mean_diff = (mu_c - mu).reshape(-1, 1)
    SB += n_c * (mean_diff @ mean_diff.T)

# -----------------------------------------
# 3) Regularize SW and form M = SW^{-1} SB
# -----------------------------------------
eps = 1e-6
SW_reg = SW + eps * np.eye(n_features)
M = np.linalg.solve(SW_reg, SB)  # safer than explicitly inverting SW_reg

# -----------------------------------------
# 4) Eigen-decomposition and sort
# -----------------------------------------
eigvals, eigvecs = np.linalg.eig(M)
idx = np.argsort(eigvals.real)[::-1]
eigvals = eigvals[idx].real
eigvecs = eigvecs[:, idx].real

# -----------------------------------------
# 5) Choose k and project
# -----------------------------------------
C = len(classes)
k = min(C - 1, n_features)   # for binary, k = 1
W = eigvecs[:, :k]           # projection matrix (n_features x k)
Z = X @ W                    # projected data (n_samples x k)

print("Global mean (mu):", mu)
print("SW (within-class scatter):\n", SW)
print("SB (between-class scatter):\n", SB)
print("\nEigenvalues (sorted, largest first):\n", eigvals)
print("\nProjection matrix W (columns are LDA directions):\n", W)
print("\nProjected data Z (first 5 rows):\n", Z[:5])

# -----------------------------------------
# 5.1) Threshold-based classification (binary; k=1)
# -----------------------------------------
if k != 1 or C != 2:
    print("\n[Info] Threshold-based classification here assumes binary classes and k=1.")
else:
    z = Z.ravel()  # 1D LDA scores
    m0 = z[y == 0].mean()
    m1 = z[y == 1].mean()
    thr = 0.5 * (m0 + m1)  # midpoint between class means

    # Decide inequality direction based on which class mean is larger
    if m1 > m0:
        y_pred = (z >= thr).astype(int)
    else:
        y_pred = (z <= thr).astype(int)

    # Metrics
    acc = (y_pred == y).mean()
    tn = ((y == 0) & (y_pred == 0)).sum()
    fp = ((y == 0) & (y_pred == 1)).sum()
    fn = ((y == 1) & (y_pred == 0)).sum()
    tp = ((y == 1) & (y_pred == 1)).sum()

    print(f"\n--- Threshold classification in LDA space ---")
    print(f"Class means: m0={m0:.6f}, m1={m1:.6f}")
    print(f"Threshold   : thr={thr:.6f}")
    print(f"Accuracy    : {acc*100:.2f}%")
    print("Confusion matrix:")
    print(f"  TN={tn}  FP={fp}")
    print(f"  FN={fn}  TP={tp}")

# -----------------------------------------
# 6) Plots
# -----------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# Left: original 2D points colored by class
for c in classes:
    axes[0].scatter(X[y == c, 0], X[y == c, 1], label=f"Class {c}")
axes[0].set_title("Original 2D Data")
axes[0].set_xlabel("x1")
axes[0].set_ylabel("x2")
axes[0].legend()

# Right: LDA projection
if k == 1:
    # 1D plot (scores along x-axis)
    for c in classes:
        axes[1].scatter(Z[y == c, 0], np.zeros((y == c).sum()), label=f"Class {c}")
    axes[1].set_title("LDA 1D Projection (k=1)")
    axes[1].set_xlabel("LD1")
    axes[1].set_yticks([])

    # Draw threshold if computed
    if C == 2:
        axes[1].axvline(thr, linestyle='--')
        axes[1].text(thr, 0.02, f"thr={thr:.2f}", ha='center')
else:
    # If multi-class, you might have k=2 (show 2D LDA space)
    for c in classes:
        axes[1].scatter(Z[y == c, 0], Z[y == c, 1], label=f"Class {c}")
    axes[1].set_title(f"LDA {k}D Projection")
    axes[1].set_xlabel("LD1")
    axes[1].set_ylabel("LD2")
    axes[1].legend()

plt.tight_layout()
plt.show()
