import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load cleaned dataset
df = pd.read_csv("data/cleaned_sales.csv",
                 parse_dates=["Order Date"])

os.makedirs("outputs", exist_ok=True)
sns.set_theme(style="whitegrid")

# Business insights
print("Total Sales:", round(df["Sales"].sum(), 2))
print("Total Profit:", round(df["Profit"].sum(), 2))
print("Total Orders:", df["Order ID"].nunique())
print("Total Customers:", df["Customer ID"].nunique())

# Create combined dashboard
fig, ax = plt.subplots(2, 3, figsize=(18, 10))

# 1. Monthly sales trend
monthly = df.resample("MS", on="Order Date")["Sales"].sum()
monthly.plot(ax=ax[0, 0], color="blue")
ax[0, 0].set_title("Monthly Sales Trend")

# 2. Category-wise sales
df.groupby("Category")["Sales"].sum().plot(
    kind="bar", ax=ax[0, 1], color="teal", rot=0)
ax[0, 1].set_title("Category-wise Sales")

# 3. Region-wise sales
df.groupby("Region")["Sales"].sum().plot(
    kind="bar", ax=ax[0, 2], color="orange", rot=0)
ax[0, 2].set_title("Region-wise Sales")

# 4. Yearly sales
df.groupby("Year")["Sales"].sum().plot(
    kind="bar", ax=ax[1, 0], color="purple", rot=0)
ax[1, 0].set_title("Yearly Sales")

# 5. Top 10 products
df.groupby("Product Name")["Sales"].sum().nlargest(10).sort_values().plot(
    kind="barh", ax=ax[1, 1], color="green")
ax[1, 1].set_title("Top 10 Products")
ax[1, 1].tick_params(axis="y", labelsize=6)

# 6. Category-wise profit
df.groupby("Category")["Profit"].sum().plot(
    kind="bar", ax=ax[1, 2], color="coral", rot=0)
ax[1, 2].set_title("Category-wise Profit")

fig.suptitle("SalesIQ - Exploratory Data Analysis", fontsize=20)
plt.tight_layout()
plt.savefig("outputs/sales_analysis.png", dpi=200)

print("\nEDA completed successfully!")
print("Dashboard saved in outputs folder.")

plt.show()