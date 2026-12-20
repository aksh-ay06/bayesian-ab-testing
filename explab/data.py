"""Loading and subsampling the Hillstrom MineThatData e-mail test (2008)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "hillstrom.csv"

ARMS = {
    "No E-Mail": "No e-mail (control)",
    "Mens E-Mail": "Men's merchandise e-mail",
    "Womens E-Mail": "Women's merchandise e-mail",
}

METRICS = {
    "conversion": "Purchase conversion",
    "visit": "Site visit",
}


def load(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["zip_code"] = df["zip_code"].replace({"Surburban": "Suburban"})  # typo in the source file
    return df


def arm_frame(df: pd.DataFrame, arm: str) -> pd.DataFrame:
    return df[df["segment"] == arm].reset_index(drop=True)


def subsample(df: pd.DataFrame, arm: str, n: int | None, rng: np.random.Generator) -> pd.DataFrame:
    """n random users from one arm, without replacement. n=None returns the whole arm."""
    arm_df = arm_frame(df, arm)
    if n is None or n >= len(arm_df):
        return arm_df
    idx = rng.choice(len(arm_df), size=n, replace=False)
    return arm_df.iloc[idx].reset_index(drop=True)
