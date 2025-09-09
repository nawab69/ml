"""
Least Squares Linear Regression for Height-Weight Prediction
This script implements least squares regression to predict weight from height
and calculates various error metrics.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Tuple, Dict


class LeastSquaresRegression:
    """
    Least Squares Linear Regression implementation from scratch
    """
    
    def __init__(self):
        self.slope = None
        self.intercept = None
        self.fitted = False
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fit the linear regression model using least squares method
        
        Formula:
        slope (m) = (n*Σ(xy) - Σ(x)*Σ(y)) / (n*Σ(x²) - (Σ(x))²)
        intercept (b) = (Σ(y) - m*Σ(x)) / n
        
        Args:
            X: Input features (height)
            y: Target values (weight)
        """
        n = len(X)
        
        # Calculate sums needed for least squares formula
        sum_x = np.sum(X)
        sum_y = np.sum(y)
        sum_xy = np.sum(X * y)
        sum_x_squared = np.sum(X ** 2)
        
        # Calculate slope and intercept
        self.slope = (n * sum_xy - sum_x * sum_y) / (n * sum_x_squared - sum_x ** 2)
        self.intercept = (sum_y - self.slope * sum_x) / n
        
        self.fitted = True
        
        print(f"Model fitted successfully!")
        print(f"Equation: Weight = {self.slope:.4f} * Height + {self.intercept:.4f}")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the fitted model
        
        Args:
            X: Input features (height)
            
        Returns:
            Predicted values (weight)
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        return self.slope * X + self.intercept


def calculate_errors(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate various error metrics
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
        
    Returns:
        Dictionary containing error metrics
    """
    errors = {}
    
    # Mean Squared Error (MSE)
    errors['MSE'] = mean_squared_error(y_true, y_pred)
    
    # Root Mean Squared Error (RMSE)
    errors['RMSE'] = np.sqrt(errors['MSE'])
    
    # Mean Absolute Error (MAE)
    errors['MAE'] = mean_absolute_error(y_true, y_pred)
    
    # R-squared (Coefficient of Determination)
    errors['R2'] = r2_score(y_true, y_pred)
    
    # Mean Absolute Percentage Error (MAPE)
    errors['MAPE'] = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    # Residual Sum of Squares (RSS)
    errors['RSS'] = np.sum((y_true - y_pred) ** 2)
    
    # Total Sum of Squares (TSS)
    errors['TSS'] = np.sum((y_true - np.mean(y_true)) ** 2)
    
    return errors


def plot_regression_results(X: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, 
                          model: LeastSquaresRegression) -> None:
    """
    Plot the regression results and residuals
    
    Args:
        X: Input features (height)
        y_true: Actual values (weight)
        y_pred: Predicted values (weight)
        model: Fitted regression model
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Scatter plot with regression line
    ax1.scatter(X, y_true, alpha=0.7, color='blue', label='Actual Data')
    ax1.plot(X, y_pred, color='red', linewidth=2, label='Regression Line')
    ax1.set_xlabel('Height (cm)')
    ax1.set_ylabel('Weight (kg)')
    ax1.set_title('Height vs Weight - Linear Regression')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Predicted vs Actual
    ax2.scatter(y_true, y_pred, alpha=0.7, color='green')
    ax2.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 
             'r--', linewidth=2, label='Perfect Prediction')
    ax2.set_xlabel('Actual Weight (kg)')
    ax2.set_ylabel('Predicted Weight (kg)')
    ax2.set_title('Predicted vs Actual Weight')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Residuals vs Fitted
    residuals = y_true - y_pred
    ax3.scatter(y_pred, residuals, alpha=0.7, color='purple')
    ax3.axhline(y=0, color='red', linestyle='--', linewidth=2)
    ax3.set_xlabel('Predicted Weight (kg)')
    ax3.set_ylabel('Residuals (kg)')
    ax3.set_title('Residuals vs Fitted Values')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Histogram of residuals
    ax4.hist(residuals, bins=20, alpha=0.7, color='orange', edgecolor='black')
    ax4.set_xlabel('Residuals (kg)')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Distribution of Residuals')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def load_data(file_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load height-weight data from CSV file
    
    Args:
        file_path: Path to the CSV file
        
    Returns:
        Tuple of (height, weight) arrays
    """
    try:
        data = pd.read_csv(file_path)
        print(f"Data loaded successfully from {file_path}")
        print(f"Dataset shape: {data.shape}")
        print(f"Columns: {list(data.columns)}")
        
        # Assuming columns are 'Height' and 'Weight'
        height = data.iloc[:, 0].values  # First column as height
        weight = data.iloc[:, 1].values  # Second column as weight
        
        return height, weight
    
    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None


def main():
    """
    Main function to run the least squares regression analysis
    """
    print("=== Least Squares Linear Regression for Height-Weight Prediction ===\n")
    
    # Load data
    data_file = "height_weight_dataset.csv"
    height, weight = load_data(data_file)
    
    if height is None or weight is None:
        print("Failed to load data. Generating sample data...")
        # Generate sample data if file loading fails
        np.random.seed(42)
        height = np.random.normal(170, 10, 100)  # Heights around 170cm
        weight = 0.5 * height + np.random.normal(0, 5, 100) - 30  # Linear relationship with noise
    
    print(f"\nDataset Statistics:")
    print(f"Number of samples: {len(height)}")
    print(f"Height - Mean: {np.mean(height):.2f} cm, Std: {np.std(height):.2f} cm")
    print(f"Weight - Mean: {np.mean(weight):.2f} kg, Std: {np.std(weight):.2f} kg")
    
    # Initialize and fit the model
    model = LeastSquaresRegression()
    model.fit(height, weight)
    
    # Make predictions
    weight_pred = model.predict(height)
    
    # Calculate errors
    print(f"\n=== Error Analysis ===")
    errors = calculate_errors(weight, weight_pred)
    
    for metric, value in errors.items():
        if metric == 'MAPE':
            print(f"{metric}: {value:.4f}%")
        elif metric == 'R2':
            print(f"{metric}: {value:.4f} ({value*100:.2f}% of variance explained)")
        else:
            print(f"{metric}: {value:.4f}")
    
    # Example predictions for new heights
    print(f"\n=== Example Predictions ===")
    example_heights = [160, 170, 180, 190]
    for h in example_heights:
        predicted_weight = model.predict(np.array([h]))[0]
        print(f"Height: {h} cm → Predicted Weight: {predicted_weight:.2f} kg")
    
    # Plot results
    plot_regression_results(height, weight, weight_pred, model)
    
    # Additional analysis
    print(f"\n=== Model Performance Summary ===")
    print(f"The model explains {errors['R2']*100:.2f}% of the variance in weight")
    print(f"On average, predictions are off by {errors['MAE']:.2f} kg")
    print(f"Root Mean Square Error: {errors['RMSE']:.2f} kg")
    
    # Check if model is reasonable
    if errors['R2'] > 0.8:
        print("✅ Model shows strong linear relationship")
    elif errors['R2'] > 0.6:
        print("⚠️ Model shows moderate linear relationship")
    else:
        print("❌ Model shows weak linear relationship")


if __name__ == "__main__":
    main()
