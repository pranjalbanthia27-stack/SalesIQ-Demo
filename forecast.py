import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Load dataset and trained model
df = pd.read_csv("data/cleaned_sales.csv",
                 parse_dates=["Order Date"])
model = joblib.load("models/sales_model.pkl")

# Historical monthly sales
monthly = df.resample("MS", on="Order Date")["Sales"].sum()

# Select forecasting period
months = int(input("Enter forecasting months (3, 6 or 12): "))

if months not in [3, 6, 12]:
    raise ValueError("Please enter 3, 6 or 12.")

# Generate future dates
dates = pd.date_range(
    start=monthly.index[-1] + pd.offsets.MonthBegin(1),
    periods=months,
    freq="MS"
)

# Generate future features
future = pd.DataFrame({"Date": dates})
future["Time"] = np.arange(len(monthly), len(monthly) + months)
future["Month"] = future["Date"].dt.month
future["Sin"] = np.sin(2 * np.pi * future["Month"] / 12)
future["Cos"] = np.cos(2 * np.pi * future["Month"] / 12)

# Predict future sales
future["Predicted Sales"] = model.predict(
    future[["Time", "Sin", "Cos"]]
).round(2)

# Display and save predictions
result = future[["Date", "Predicted Sales"]]
print("\nFuture Sales Forecast:")
print(result.to_string(index=False))

result.to_csv("outputs/future_forecast.csv", index=False)

# Visualize historical and predicted sales
plt.figure(figsize=(12, 6))

plt.plot(monthly.index, monthly.values,
         label="Historical Sales", color="blue")

plt.plot(future["Date"], future["Predicted Sales"],
         marker="o", linestyle="--",
         color="green", label="Forecasted Sales")

plt.title("SalesIQ - Future Sales Forecast")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("outputs/future_forecast.png", dpi=200)

print("\nForecast generated successfully!")
plt.show()