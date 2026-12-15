
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Create 500x5 Crop Yield dataset
rng = np.random.default_rng(10)

df = pd.DataFrame({
    "Rainfall": np.round(rng.uniform(400, 1500, 500), 1),
    "Fertilizer": np.round(rng.uniform(20, 120, 500), 1),
    "Crop": rng.choice(["Rice", "rice", "Wheat", "Maize ", "Cotton"], 500),
    "Temperature": np.round(rng.uniform(18, 38, 500), 1),
    "Yield": np.round(rng.uniform(1.5, 6.5, 500), 2)
})

# Add missing values
df.loc[[2, 14, 30, 58], "Fertilizer"] = np.nan
df.loc[[5, 22, 47], "Crop"] = np.nan

# Add 4 duplicate records
df = pd.concat([df, df.iloc[:4]], ignore_index=True)
df.to_csv("crop_500.csv", index=False)

# 1. Load and Inspect
data = pd.read_csv("crop_500.csv")
before = len(data)

print("Shape:", data.shape)
print(data.head(3))
print("Missing:\n", data.isnull().sum())
print("Duplicates:", data.duplicated().sum())

# 2. Clean Duplicates and Missing Values
data = data.drop_duplicates().reset_index(drop=True)

for col in ["Rainfall", "Fertilizer", "Temperature", "Yield"]:
    data[col] = data[col].fillna(data[col].median())

data["Crop"] = data["Crop"].fillna(
    data["Crop"].mode()[0]
).str.strip().str.title()

# 3. Encode and Min-Max Scale
data = pd.get_dummies(data, columns=["Crop"], dtype=int)

num_cols = ["Rainfall", "Fertilizer", "Temperature", "Yield"]

data[num_cols] = (
    data[num_cols] - data[num_cols].min()
) / (
    data[num_cols].max() - data[num_cols].min()
)

# 4. Five NumPy Operations
r = data["Rainfall"].to_numpy()
y_arr = data["Yield"].to_numpy()

print("Mean:", round(np.mean(y_arr), 3))
print("Median:", round(np.median(y_arr), 3))
print("Standard Deviation:", round(np.std(y_arr), 3))

print("Percentiles:",
      np.round(np.percentile(y_arr, [25, 75]), 3))

print("Correlation:",
      round(np.corrcoef(r, y_arr)[0, 1], 3))

# 5. Before vs After Comparison
comp = pd.DataFrame({
    "Stage": ["Before", "After"],
    "Records": [before, len(data)]
})

print(comp)

plt.bar(
    comp["Stage"],
    comp["Records"],
    color=["tomato", "mediumseagreen"]
)

plt.title("Before vs After Preprocessing")
plt.ylabel("Records")
plt.show()

# 6. Export Processed Dataset
data.to_csv("clean_crop_p3.csv", index=False)
data.to_excel("clean_crop_p3.xlsx", index=False)

print("Dataset exported successfully!")
