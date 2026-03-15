import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

# 1. GET THE DATA
data = fetch_california_housing()
X = data.data[:, [0]]  # We use 'Median Income' as our feature
y = data.target.reshape(-1, 1) # House prices

# 2. SCALE THE DATA (Important: Gradient Descent fails without this)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. BUILD THE BRAIN FROM SCRATCH (Gradient Descent)
weights = 0.0
bias = 0.0
learning_rate = 0.01
iterations = 1000
n = len(y)

for i in range(iterations):
    # Predict
    y_pred_scratch = weights * X_scaled + bias
    
    # Calculate how much to "nudge" (Gradients)
    dw = (1/n) * np.sum(X_scaled * (y_pred_scratch - y))
    db = (1/n) * np.sum(y_pred_scratch - y)
    
    # Update weights (The Learning step)
    weights -= learning_rate * dw
    bias -= learning_rate * db

# 4. RUN THE PRO VERSION (Scikit-Learn)
sklearn_model = LinearRegression()
sklearn_model.fit(X_scaled, y)
y_pred_sklearn = sklearn_model.predict(X_scaled)

# 5. SHOW THE COMPARISON
print("--- PERFORMANCE METRICS ---")
print(f"Scratch MSE: {mean_squared_error(y, y_pred_scratch):.4f}")
print(f"Sklearn MSE: {mean_squared_error(y, y_pred_sklearn):.4f}")
print(f"\nScratch R2:  {r2_score(y, y_pred_scratch):.4f}")
print(f"Sklearn R2:  {r2_score(y, y_pred_sklearn):.4f}")

# 6. PLOT THE GRAPH
plt.scatter(X_scaled[:100], y[:100], color='gray', label='Actual Data (subset)')
plt.plot(X_scaled[:100], y_pred_scratch[:100], color='red', label='Manual Line')
plt.plot(X_scaled[:100], y_pred_sklearn[:100], color='blue', linestyle='--', label='Sklearn Line')
plt.legend()
plt.title("Manual vs. Sklearn Linear Regression")
plt.show()