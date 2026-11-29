import pandas as pd

# Load dataset
df = pd.read_csv("data/sales.csv", encoding="latin1")

# Remove exact duplicates
df = df.drop_duplicates()

# Convert date columns
df["Order Date"] = pd.to_datetime(df["Order Date"], format="%m/%d/%Y")
df["Ship Date"] = pd.to_datetime(df["Ship Date"], format="%m/%d/%Y")

# Feature engineering
df["Year"] = df["Order Date"].dt.year
df["Month"] = df["Order Date"].dt.month
df["Month Name"] = df["Order Date"].dt.month_name()
df["Day"] = df["Order Date"].dt.day
df["Shipping Days"] = (df["Ship Date"] - df["Order Date"]).dt.days

# Sort by order date
df = df.sort_values("Order Date")

# Save processed dataset
df.to_csv("data/cleaned_sales.csv", index=False)

print("Data preprocessing completed successfully!")
print("Dataset Shape:", df.shape)
print("Missing Values:", df.isnull().sum().sum())
print("Date Range:", df["Order Date"].min(), "to", df["Order Date"].max())
print("Cleaned dataset saved successfully!")