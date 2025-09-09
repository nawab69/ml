import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


data = pd.read_csv('height_weight_dataset.csv')

# Check the first few rows
print(data.head())

# Extract features and target
X = data[['Height']].values  # shape (n_samples, 1)
y = data['Weight'].values    # shape (n_samples,)
# Flatten to 1D arrays
x = X.ravel().astype(float)     # (n,)
y = y.astype(float)             # (n,)

# ---- OLS from scratch ----
def fit_ols(x, y):
    xm, ym = x.mean(), y.mean()
    dx = x - xm
    dy = y - ym
    denom = np.sum(dx**2)
    if denom == 0:
        raise ValueError("All x values are identical; slope undefined.")
    b1 = np.sum(dx * dy) / denom          # slope
    b0 = ym - b1 * xm                      # intercept
    return b0, b1

def predict(x, b0, b1):
    return b0 + b1 * x

def errors(y, yhat):
    r = y - yhat
    sse = np.sum(r**2)
    mse = sse / len(y)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(r))
    sst = np.sum((y - y.mean())**2)
    r2 = 1 - sse / sst if sst > 0 else 1.0
    return {"SSE": sse, "MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}

# Fit
b0, b1 = fit_ols(x, y)
yhat = predict(x, b0, b1)
errs = errors(y, yhat)

print(f"Fitted line: Weight ≈ {b0:.4f} + {b1:.4f} * Height")
for k in ["SSE","MSE","RMSE","MAE","R2"]:
    print(f"{k}: {errs[k]:.4f}")

# ---- quick plot ----
order = np.argsort(x)
plt.scatter(x, y, s=12, label="data")
plt.plot(x[order], yhat[order], linewidth=2, label="OLS fit")
plt.xlabel("Height"); plt.ylabel("Weight"); plt.legend(); plt.show()
