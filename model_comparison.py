
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE = Path(__file__).resolve().parent

(BASE / "models").mkdir(exist_ok=True)
(BASE / "outputs").mkdir(exist_ok=True)

# 1. Load dataset
df = pd.read_csv(
    BASE / "data/cleaned_sales.csv",
    parse_dates=["Order Date"]
)

monthly = df.resample(
    "MS", on="Order Date"
)["Sales"].sum().reset_index()

# 2. Feature engineering
monthly["Time"] = np.arange(len(monthly))

monthly["Sin"] = np.sin(
    2 * np.pi * monthly["Order Date"].dt.month / 12
)

monthly["Cos"] = np.cos(
    2 * np.pi * monthly["Order Date"].dt.month / 12
)

features = ["Time", "Sin", "Cos"]

# 3. Chronological data splitting
train = monthly[monthly["Order Date"].dt.year < 2016]

validation = monthly[
    monthly["Order Date"].dt.year == 2016
]

development = monthly[
    monthly["Order Date"].dt.year < 2017
]

test = monthly[
    monthly["Order Date"].dt.year == 2017
]

# 4. Define ML models
models = {
    "Linear Regression": LinearRegression(),

    "Ridge Regression": Ridge(alpha=1.0),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=2,
        random_state=42
    )
}

# 5. Evaluation function
def evaluate(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted)
    }

# 6. Validation comparison
results = []

for name, model in models.items():

    model.fit(train[features], train["Sales"])

    predicted = model.predict(validation[features])

    scores = evaluate(validation["Sales"], predicted)

    results.append({
        "Model": name,
        **scores
    })

comparison = pd.DataFrame(results)
comparison = comparison.sort_values("MAE")

best_name = comparison.iloc[0]["Model"]

print("\n===== VALIDATION RESULTS (2016) =====")
print(comparison.round(4).to_string(index=False))

print("\nSelected Model:", best_name)

# 7. Final test evaluation
best_model = models[best_name]

best_model.fit(
    development[features],
    development["Sales"]
)

predicted = best_model.predict(test[features])

test_scores = evaluate(test["Sales"], predicted)

# Seasonal baseline: previous year's monthly sales
baseline = validation["Sales"].to_numpy()

baseline_scores = evaluate(test["Sales"], baseline)

improvement = (
    (baseline_scores["MAE"] - test_scores["MAE"])
    / baseline_scores["MAE"]
) * 100

print("\n===== FINAL TEST RESULTS (2017) =====")

for metric, value in test_scores.items():
    print(f"{metric}: {value:,.4f}")

print(f"\nBaseline MAE: {baseline_scores['MAE']:,.2f}")
print(f"MAE Improvement: {improvement:.2f}%")

# 8. Save comparison results
comparison.to_csv(
    BASE / "outputs/model_comparison.csv",
    index=False
)

pd.DataFrame([{
    "Model": best_name,
    **test_scores,
    "Baseline MAE": baseline_scores["MAE"],
    "Improvement": improvement
}]).to_csv(
    BASE / "outputs/best_model_metrics.csv",
    index=False
)

# 9. Model comparison graph
plt.figure(figsize=(10, 5))

plt.bar(
    comparison["Model"],
    comparison["MAE"],
    color=["seagreen", "steelblue", "orange", "purple"]
)

plt.title("SalesIQ - Model Comparison (2016 Validation)")
plt.ylabel("Mean Absolute Error")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    BASE / "outputs/model_comparison.png",
    dpi=150
)

plt.close()

# 10. Actual vs predicted graph
plt.figure(figsize=(10, 5))

plt.plot(
    test["Order Date"],
    test["Sales"],
    marker="o",
    label="Actual Sales"
)

plt.plot(
    test["Order Date"],
    predicted,
    marker="s",
    label="Predicted Sales"
)

plt.title(f"SalesIQ - {best_name} Evaluation (2017)")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    BASE / "outputs/best_model_evaluation.png",
    dpi=150
)

plt.close()

# 11. Retrain selected model on complete dataset
best_model.fit(monthly[features], monthly["Sales"])

joblib.dump(
    best_model,
    BASE / "models/best_sales_model.pkl"
)

print("\nBest model saved successfully!")
print("Model comparison completed!")
