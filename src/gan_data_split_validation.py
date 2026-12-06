
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
file_path = ROOT / "results" / "phase3_scaffold_split.csv"

df = pd.read_csv(file_path)

print("=" * 60)
print("PHASE 5 - TRAIN/TEST SPLIT AUDIT")
print("=" * 60)

print("\nColumns:")
print(df.columns.tolist())

print("\nDataset shape:")
print(df.shape)

print("\nFirst 10 rows:")
print(df.head(10).to_string(index=False))

print("\nUnique values per column:")
for column in df.columns:
    print(f"\n{column}:")
    print(df[column].value_counts(dropna=False).head(10).to_string())

print("\n" + "=" * 60)
