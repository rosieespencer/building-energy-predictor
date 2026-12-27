""" This module contains functions for loading and preprocessing the ENB2012 dataset.
The dataset is expected to be in the 'data' directory, and the module will handle loading
the data, renaming columns, and dropping duplicates and missing values."""

# Import necessary libraries
from pathlib import Path 
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]  # Determine location of the root directory
COLUMNS = [f"X{i}" for i in range(1, 9)] + ["Y1", "Y2"] # Define the column names for the dataset

# Load the dataset
def load_data():
    df = pd.read_excel(ROOT / "data" / "ENB2012_data.xlsx")
    df = df.iloc[:, :10].copy()
    df.columns = [f"X{i}" for i in range(1, 9)] + ["Y1", "Y2"] # Assign column labels
    df = df[COLUMNS].drop_duplicates() # Removes duplicate rows in columns
    for col in COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce") # Convert values to numbers
    return df.dropna(subset=["Y1"]) # Removes rows where the Y1 column is missing (value of NaN)

if __name__ == "__main__":
    data = load_data()
    print(data.shape)
    print(data.isna().sum())
    print(data.describe())