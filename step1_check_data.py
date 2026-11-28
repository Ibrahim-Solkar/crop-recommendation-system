import pandas as pd

# 1. Load the dataset
df = pd.read_csv("data/Crop_recommendation.csv")

# 2. Print basic structure
print("--- Dataset Shape (Rows, Columns) ---")
print(df.shape)

print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Missing Values Check ---")
print(df.isnull().sum())

print("\n--- Duplicate Rows Check ---")
print("Exact duplicates:", df.duplicated().sum())

print("\n--- Number of Samples per Crop (22 Crops) ---")
print(df["label"].value_counts())

print("\n--- Feature Min & Max Ranges (Useful for Web App Sliders) ---")
print(df.drop(columns=["label"]).agg(["min", "max", "mean"]).round(2))