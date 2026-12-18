"""Helpers to load and summarize competition_results.csv.

Works inside a Kaggle notebook (uses the attached dataset when present) and
anywhere else (falls back to the file on GitHub).
"""
import os

import pandas as pd

RAW_URL = (
    "https://raw.githubusercontent.com/gabrielcastroramos/kaggle-courses/"
    "main/data/competition_results.csv"
)
FILENAME = "competition_results.csv"


def find_local_csv(search_root="/kaggle/input"):
    """Return the path of competition_results.csv under search_root, or None."""
    for root, _, files in os.walk(search_root):
        if FILENAME in files:
            return os.path.join(root, FILENAME)
    return None


def load_results():
    """Load the results table as a DataFrame."""
    path = find_local_csv()
    return pd.read_csv(path if path else RAW_URL)


def first_places(df):
    """Competitions where the final placement was 1st."""
    cols = ["competition", "type", "metric", "best_score", "participants"]
    return df.loc[df["placement"] == 1, cols].reset_index(drop=True)
