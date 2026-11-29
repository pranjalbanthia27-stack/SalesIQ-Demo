import pandas as pd
import numpy as np
import os

rng = np.random.default_rng(42)
rows = []

products = {
    "Furniture": ["Chairs", "Tables", "Bookcases"],
    "Technology": ["Phones", "Accessories", "Machines"],
    "Office Supplies": ["Paper", "Binders", "Storage"]
}

locations = [
    ("West", "California", "Los Angeles", 90001),
    ("East", "New York", "New York City", 10001),
    ("Central", "Texas", "Dallas", 75201),
    ("South", "Florida", "Miami", 33101)
]

for i in range(10000):
    date = pd.Timestamp("2014-01-01") + pd.Timedelta(
        days=int(rng.integers(0, 1461))
    )

    category = rng.choice(list(products))
    subcategory = rng.choice(products[category])
    region, state, city, postal = locations[rng.integers(4)]

    quantity = int(rng.integers(1, 10))
    discount = float(rng.choice([0, 0.1, 0.2, 0.3]))
    customer = int(rng.integers(1, 801))

    trend = 1 + 0.12 * (date.year - 2014)
    season = 1.4 if date.month >= 10 else 1

    sales = round(
        rng.uniform(10, 100) * quantity *
        trend * season * (1 - discount), 2
    )

    profit = round(sales * (0.25 - discount), 2)

    rows.append({
        "Row ID": i + 1,
        "Order ID": f"ORD-{i+1:05d}",
        "Order Date": date.strftime("%m/%d/%Y"),
        "Ship Date": (
            date + pd.Timedelta(days=int(rng.integers(1, 8)))
        ).strftime("%m/%d/%Y"),
        "Ship Mode": rng.choice([
            "Standard Class", "Second Class",
            "First Class", "Same Day"
        ]),
        "Customer ID": f"CUST-{customer:04d}",
        "Customer Name": f"Demo Customer {customer}",
        "Segment": rng.choice([
            "Consumer", "Corporate", "Home Office"
        ]),
        "Country": "United States",
        "City": city,
        "State": state,
        "Postal Code": postal,
        "Region": region,
        "Product ID": f"PROD-{subcategory}",
        "Category": category,
        "Sub-Category": subcategory,
        "Product Name": f"Demo {subcategory}",
        "Sales": sales,
        "Quantity": quantity,
        "Discount": discount,
        "Profit": profit
    })

df = pd.DataFrame(rows)

os.makedirs("data", exist_ok=True)
df.to_csv("data/sales.csv", index=False)

print("Synthetic dataset generated successfully!")
print("Dataset shape:", df.shape)
print("Saved at: data/sales.csv")