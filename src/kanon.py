"""k-anonymization of quasi-identifiers by generalization and suppression."""
import numpy as np
import pandas as pd

from src import config

MARRIED = {"Married-civ-spouse", "Married-AF-spouse", "Married-spouse-absent"}


def generalize(df: pd.DataFrame, age_bin: int) -> pd.DataFrame:
    """Coarsen quasi-identifiers. Age is binned to the midpoint of an age_bin-year bin."""
    out = df.copy()
    out["age"] = (df["age"] // age_bin) * age_bin + age_bin // 2
    out["marital-status"] = np.where(df["marital-status"].isin(MARRIED), "Married", "Not-married")
    out["native-country"] = np.where(df["native-country"] == "United-States", "United-States", "Other")
    out["race"] = np.where(df["race"] == "White", "White", "Other")
    return out


def group_sizes(df: pd.DataFrame) -> pd.Series:
    """For each row, the number of rows sharing its quasi-identifier values."""
    qis = config.QUASI_IDENTIFIERS
    return df.groupby(qis)[qis[0]].transform("size")


def k_anonymize(df: pd.DataFrame, k: int, age_bin: int) -> pd.DataFrame:
    """Generalize, then remove rows in groups smaller than k."""
    out = generalize(df, age_bin)
    return out[group_sizes(out) >= k].reset_index(drop=True)