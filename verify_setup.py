import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("=" * 50)
print("  AI DEVELOPMENT ENVIRONMENT TEST")
print("=" * 50)

# NumPy test
arr = np.array([1, 2, 3, 4, 5])
print(f"\nNumPy array: {arr}")
print(f"Mean: {arr.mean()}, Std: {arr.std():.2f}")

# Pandas test
df = pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [2, 4, 5, 4, 5]})
print(f"\nPandas DataFrame:\n{df}")

# Scikit-learn test
model = LinearRegression()
model.fit(df[["x"]], df["y"])
prediction = model.predict([[6]])
print(f"\nLinear Regression prediction for x=6: {prediction[0]:.2f}")

# PyTorch test
tensor = torch.randn(3, 3)
print(f"\nPyTorch random tensor:\n{tensor}")
print(f"Tensor device: {tensor.device}")

# Matplotlib test
plt.figure(figsize=(8, 4))
plt.plot(df["x"], df["y"], "bo-", label="Actual")
plt.plot([6], prediction, "r*", markersize=15, label="Predicted")
plt.xlabel("X")
plt.ylabel("Y")
plt.title("AI Dev Environment Test Plot")
plt.legend()
plt.savefig("test_plot.png")
print("\nMatplotlib plot saved to test_plot.png")

print("\n" + "=" * 50)
print("  ALL TESTS PASSED!")
print("=" * 50)