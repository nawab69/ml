import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

class LogisticRegressionGD:
    def __init__(self, lr=0.01, n_iters=1000):
        self.n_iters = n_iters
        self.lr = lr
        self.weights = None
        self.bias = None
    
    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-x))
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features, dtype=np.float64)
        self.bias = 0

        for _ in range(self.n_iters):
            linear_model = np.dot(X, self.weights) + self.bias
            y_pred = self._sigmoid(linear_model)

            # Gradients
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)

            # Update params
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
    
    def predict_proba(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        return self._sigmoid(linear_model)
    
    def predict(self, X, threshold=0.5):
        y_pred_proba = self.predict_proba(X)
        return np.where(y_pred_proba >= threshold, 1, 0)


# ---------------- Main ---------------- #
if __name__ == "__main__":
    bc = datasets.load_breast_cancer()
    X, y = bc.data, bc.target

    # --- Use only first 2 features for visualization --- #
    X = X[:, :2]  # Mean Radius and Mean Texture

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    model = LogisticRegressionGD(lr=0.01, n_iters=5000)
    model.fit(X_train, y_train)

    print("Weights:", model.weights)
    print("Bias:", model.bias)

    # Predictions & evaluation
    y_pred = model.predict(X_test)
    print("Accuracy_score:", accuracy_score(y_test, y_pred))

    # ---------------- Plot Decision Boundary ---------------- #
    plt.figure(figsize=(8, 6))

    # Scatter plot of training data
    plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap=plt.cm.Paired, edgecolors="k")

    # Create grid for contour
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))

    # Predict probabilities for grid
    grid = np.c_[xx.ravel(), yy.ravel()]
    probs = model.predict_proba(grid).reshape(xx.shape)

    # Plot decision boundary and probability background
    plt.contourf(xx, yy, probs, alpha=0.3, cmap=plt.cm.Paired)
    plt.contour(xx, yy, probs, levels=[0.5], colors="red", linewidths=2)

    plt.xlabel("Mean Radius (Feature 1)")
    plt.ylabel("Mean Texture (Feature 2)")
    plt.title("Logistic Regression Decision Boundary (Breast Cancer Dataset)")
    plt.show()
