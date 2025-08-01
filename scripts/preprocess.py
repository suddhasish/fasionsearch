import pandas as pd

# Load your dataset
df = pd.read_csv("data/myntra.csv")
df.columns = df.columns.str.strip()  # Strip column names to avoid errors

# Ensure required columns exist
required_cols = ['p_id', 'name', 'brand', 'price', 'description']
missing_cols = [col for col in required_cols if col not in df.columns]

if missing_cols:
    raise ValueError(f"Missing columns in dataset: {missing_cols}")

# Drop rows with missing values in required columns
df.dropna(subset=['name', 'brand', 'price', 'description'], inplace=True)

# Create a combined 'text' field for embedding
df['text'] = df.apply(lambda row: f"{row['brand']} {row['name']} costing Rs.{row['price']}. {row['description']}", axis=1)

# Save cleaned data
df[['p_id', 'text']].to_csv("data/myntra_cleaned.csv", index=False)

print("✅ Preprocessing complete. Saved to data/myntra_cleaned.csv.")
