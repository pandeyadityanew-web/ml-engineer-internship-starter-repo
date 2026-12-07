import pandas as pd

df = pd.read_parquet("data/clean/clean.parquet")

print("\nFIRST FIVE ROWS")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nMISSING VALUES")
print(df.isna().sum())

print("\nSPLIT DISTRIBUTION")
print(df["split"].value_counts())

print("\nANOMALY DISTRIBUTION")
print(pd.crosstab(df["split"], df["is_anomaly"]))
