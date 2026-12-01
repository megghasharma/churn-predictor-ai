"""
Feature engineering shared by training (train_model.py) and the app (app.py),
so a customer typed into the app is encoded exactly as in training.
"""

import pandas as pd

GENDERS = ["Female", "Male", "Other"]
REGIONS = sorted(["London", "South East", "South West", "Midlands", "North West",
                  "North East", "Scotland", "Wales", "East Anglia"])
TENURE_EDGES = [0, 6, 12, 24, 60, 120]
TENURE_LABELS = ["0-6m", "6-12m", "1-2y", "2-5y", "5y+"]

# Codes are alphabetical, which is what sklearn's LabelEncoder produced in
# earlier versions of this project, so the encoding is unchanged.
GENDER_CODES = {g: i for i, g in enumerate(sorted(GENDERS))}
REGION_CODES = {r: i for i, r in enumerate(REGIONS)}
TENURE_CODES = {b: i for i, b in enumerate(sorted(TENURE_LABELS))}

FEATURE_COLS = [
    "age", "tenure_months", "monthly_spend_gbp", "num_rentals_12m",
    "digital_engagement_score", "pricing_satisfaction", "service_satisfaction",
    "nps_score", "loyalty_member", "complaints_last_6m",
    "spend_per_rental", "satisfaction_avg", "is_young",
    "high_complaints", "low_engagement",
    "gender_enc", "region_enc", "tenure_bin_enc",
]


def _encode(series: pd.Series, codes: dict, name: str) -> pd.Series:
    out = series.map(codes)
    if out.isna().any():
        bad = sorted(series[out.isna()].astype(str).unique())
        raise ValueError(f"Unknown {name} value(s): {bad}")
    return out.astype(int)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model's feature matrix for raw customer rows."""
    df = df.copy()
    df["spend_per_rental"] = df["monthly_spend_gbp"] / (df["num_rentals_12m"] + 1)
    df["satisfaction_avg"] = (df["pricing_satisfaction"] + df["service_satisfaction"]) / 2
    df["is_young"] = (df["age"] < 26).astype(int)
    df["high_complaints"] = (df["complaints_last_6m"] >= 2).astype(int)
    df["low_engagement"] = (df["digital_engagement_score"] < 0.2).astype(int)
    tenure_bin = pd.cut(df["tenure_months"], bins=TENURE_EDGES, labels=TENURE_LABELS).astype(str)
    df["gender_enc"] = _encode(df["gender"], GENDER_CODES, "gender")
    df["region_enc"] = _encode(df["region"], REGION_CODES, "region")
    df["tenure_bin_enc"] = _encode(tenure_bin, TENURE_CODES, "tenure (must be 1 to 120 months)")
    return df[FEATURE_COLS]
