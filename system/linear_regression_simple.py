import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load CSV
data = pd.read_csv('height_weight_dataset.csv')

# Check the first few rows
print(data.head())

# Extract features and target
X = data[['Height']].values  # shape (n_samples, 1)
y = data['Weight'].values    # shape (n_samples,)

# Linear Regression using Least Squares
# Equation: y = b0 + b1*x
# Where: b1 = Σ(xi - x̄)(yi - ȳ) / Σ(xi - x̄)²
#        b0 = ȳ - b1*x̄
class LinearRegressionLSE:
    def __init__(self):
        self.b0 = None  # intercept
        self.b1 = None  # slope

    def fit_ols(self, x, y):
        xm, ym = x.mean(), y.mean()
        dx = x - xm
        dy = y - ym
        denom = np.sum(dx**2)
        if denom == 0:
            raise ValueError("All x values are identical; slope undefined.")
        b1 = np.sum(dx * dy) / denom          # slope
        b0 = ym - b1 * xm                      # intercept
        return b0, b1

    def fit(self, X, y):
        # Extract single feature from X (assuming X has shape (n, 1))
        x = X.flatten()
        self.b0, self.b1 = self.fit_ols(x, y)

    def predict(self, X):
        # Extract single feature from X (assuming X has shape (n, 1))
        x = X.flatten()
        return self.b0 + self.b1 * x

# Train the model
model = LinearRegressionLSE()
model.fit(X, y)

print("Weights (slope and bias):", [model.b1, model.b0])

# Make predictions
y_pred = model.predict(X)

# Calculate errors
def mean_squared_error(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def mean_absolute_error(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def root_mean_squared_error(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

# Calculate error metrics
mse = mean_squared_error(y, y_pred)
mae = mean_absolute_error(y, y_pred)
rmse = root_mean_squared_error(y, y_pred)

print("\nError Metrics:")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")

# Compare first 5 predictions
comparison = pd.DataFrame({'Actual': y[:5], 'Predicted': y_pred[:5]})
print("\nFirst 5 predictions:")
print(comparison)

# Plot
plt.scatter(X, y, color='blue', label='Actual')
plt.plot(X, y_pred, color='red', label='Predicted')
plt.xlabel('Height')
plt.ylabel('Weight')
plt.title('Linear Regression (Least Squares)')
plt.legend()
plt.show()
