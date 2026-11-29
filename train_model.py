import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

# Load cleaned dataset
df = pd.read_csv("data/cleaned_sales.csv",
                 parse_dates=["Order Date"])

# Calculate monthly sales
monthly = df.resample("MS", on="Order Date")["Sales"].sum().reset_index()

# Create time and seasonal features
monthly["Time"] = np.arange(len(monthly))
monthly["Month"] = monthly["Order Date"].dt.month
monthly["Sin"] = np.sin(2 * np.pi * monthly["Month"] / 12)
monthly["Cos"] = np.cos(2 * np.pi * monthly["Month"] / 12)

features = ["Time", "Sin", "Cos"]

# Chronological train-test split
train = monthly.iloc[:-12]
test = monthly.iloc[-12:]

X_train = train[features]
y_train = train["Sales"]
X_test = test[features]
y_test = test["Sales"]

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict test sales
predictions = model.predict(X_test)

# Model evaluation
print("Model Evaluation")
print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, predictions)), 2))
print("R2 Score:", round(r2_score(y_test, predictions), 4))

# Seasonal baseline comparison
baseline = train["Sales"].iloc[-12:].to_numpy()
print("Baseline MAE:", round(mean_absolute_error(y_test, baseline), 2))

# Plot actual vs predicted sales
plt.figure(figsize=(12, 6))
plt.plot(test["Order Date"], y_test, marker="o", label="Actual Sales")
plt.plot(test["Order Date"], predictions, marker="s", label="Predicted Sales")
plt.title("SalesIQ - Actual vs Predicted Sales")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)
plt.tight_layout()

# Save graph
os.makedirs("outputs", exist_ok=True)
plt.savefig("outputs/model_evaluation.png")

# Retrain using all available data
model.fit(monthly[features], monthly["Sales"])

# Save trained model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/sales_model.pkl")

print("\nModel trained and saved successfully!")

plt.show()