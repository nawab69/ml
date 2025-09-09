import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# load csv
data=pd.read_csv("./HeightWeight.csv")

# Cheak data
print(data.head())

# Extract feature and target
X= data[['Height']].values #shape (n_samples,1)
y= data['Weight'].values # shape (n_samples,)

# Linear Regress using Least Squares
class LinearRegressionLSE:
    def __init__(self):
        self.weights=None
        pass
    
    def fit(self, X,y):
        # Add bias term
        X_bias=np.c_[X, np.ones(X.shape[0])]
        self.weights = np.linalg.inv(X_bias.T @ X_bias) @ X_bias.T @ y
    def predict(self,X):
        X_bias=np.c_[X, np.ones(X.shape[0])]
        return X_bias@self.weights

# Train the model
model = LinearRegressionLSE()
model.fit(X, y)

print("Weights (slope and bias):", model.weights)

# Make predictions
y_pred = model.predict(X)

# Compare first 5 predictions
comparison = pd.DataFrame({'Actual': y[:5], 'Predicted': y_pred[:5]})
print(comparison)

plt.scatter(X,y, color='blue', label="Actual")
plt.plot(X,y_pred, color="red", label="Predicted")
plt.xlabel("Height")
plt.ylabel("Weight")
plt.legend()
plt.show()