# Minimal probability estimation + Bayes with make_classification
from sklearn.datasets import make_classification
import numpy as np

def bayes_posterior(P_H, P_E_given_H, P_E):
    """Return P(H|E) = P(E|H) * P(H) / P(E)."""
    return (P_E_given_H * P_H) / P_E

# 1) Make a simple binary dataset (2 features)
X, y = make_classification(
    n_samples=1000, n_features=2, n_informative=2, n_redundant=0,
    n_classes=2, class_sep=1.2, random_state=0
)

# 2) Define the evidence event: E = (feature_0 > 0)
E = X[:, 0] > 0

# 3) Estimate probabilities directly from frequencies
P_H = np.mean(y == 1)                  # P(H)
P_E = np.mean(E)                       # P(E)
P_E_given_H = np.mean(E[y == 1])       # P(E|H)
# P_H_given_E_emp = np.mean(y[E] == 1)   # empirical P(H|E)

# 4) Bayes' theorem via function
P_H_given_E_bayes = bayes_posterior(P_H, P_E_given_H, P_E)

# 5) Print results
print("Counts:",
      f"n={len(y)}  n(E)={E.sum()}  n(H)={(y==1).sum()}  n(E∧H)={(E & (y==1)).sum()}")

print(f"P(H)            = {P_H:.4f}")
print(f"P(E)            = {P_E:.4f}")
print(f"P(E|H)          = {P_E_given_H:.4f}")
print("-" * 36)
print(f"P(H|E) (Bayes)  = {P_H_given_E_bayes:.4f}")
# print(f"P(H|E) (Empir.) = {P_H_given_E_emp:.4f}")
