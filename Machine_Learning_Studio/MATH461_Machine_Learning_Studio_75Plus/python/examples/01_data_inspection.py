"""Inspect the built-in Wine dataset: shape, types, missingness and summaries."""
import pandas as pd
from sklearn.datasets import load_wine

data = load_wine(as_frame=True)
df = data.frame
print("Shape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isna().sum())
print("\nSummary:\n", df.describe().T)
print("\nClass counts:\n", df.target.value_counts().sort_index())
