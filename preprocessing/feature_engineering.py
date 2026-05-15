"""
Feature engineering utilities for the Immovlan price prediction project.

This module:
- Loads the geographically enriched dataset
- Clips selected numerical feature outliers
- Creates engineered features used across multiple models
- Replaces infinite values caused by divisions
- Builds X and y for machine learning
- Returns numeric and categorical column lists

Input:
- Data/immovlan_dataset_with_coordinates.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ===============================
# PATHS
# ===============================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
INPUT_PATH = DATA_DIR / "processed" / "immovlan_dataset_with_coordinates.csv"


# ===============================
# CONFIG
# ===============================
CLIP_COLUMNS = [
    "Living Area",
    "Surface of the land",
    "Number of rooms",
    "Garden Area",
    "Terrace Area",
]

DROP_COLUMNS = [
    "Price",
    "Zip Code",
    "Municipality",
    "Type of sale",
    "price_per_m2",
    "State of the building",
]


def load_data(path: Path = INPUT_PATH) -> pd.DataFrame:
    """Load the enriched dataset used for model training."""
    return pd.read_csv(path)


def clip_feature_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clip selected numerical feature columns using the 1st and 99th percentiles.

    This helps reduce the effect of extreme feature values while keeping
    the rows in the dataset.
    """
    df = df.copy()

    for col in CLIP_COLUMNS:
        low = df[col].quantile(0.01)
        high = df[col].quantile(0.99)
        df[col] = df[col].clip(low, high)

    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create additional engineered features for the ML models.

    Features created:
    - area_per_room
    - total_outdoor_area
    - land_ratio
    - outdoor_ratio
    - facade_density
    - closest_city_distance
    """
    df = df.copy()

    rooms = df["Number of rooms"].replace(0, np.nan)
    living = df["Living Area"].replace(0, np.nan)
    land = df["Surface of the land"].replace(0, np.nan)

    # Property size efficiency
    df["area_per_room"] = living / rooms

    # Outdoor area
    df["total_outdoor_area"] = (
        df["Garden Area"].fillna(0) + df["Terrace Area"].fillna(0)
    )

    # Land usage
    df["land_ratio"] = living / land

    # Outdoor importance relative to living space
    df["outdoor_ratio"] = df["total_outdoor_area"] / living

    # Compactness / openness of the building
    df["facade_density"] = df["Number of facades"] / rooms

    # Closest major city distance
    df["closest_city_distance"] = df[
        ["dist_brussels", "dist_antwerp", "dist_ghent"]
    ].min(axis=1)

    # Replace infinities caused by division
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    return df


def build_feature_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build the machine learning feature matrix X and target y.

    Returns:
    - X: feature dataframe
    - y: target series (Price)
    """
    X = df.drop(columns=DROP_COLUMNS)
    y = df["Price"]

    return X, y


def get_column_types(X: pd.DataFrame) -> tuple[pd.Index, pd.Index]:
    """
    Return numeric and categorical column lists from X.
    """
    numeric_cols = X.select_dtypes(include=["number"]).columns
    categorical_cols = X.select_dtypes(include=["object"]).columns

    return numeric_cols, categorical_cols


def prepare_model_data(
    path: Path = INPUT_PATH,
) -> tuple[pd.DataFrame, pd.Series, pd.Index, pd.Index]:
    """
    Full feature engineering pipeline for model training.

    Steps:
    - load enriched dataset
    - clip feature outliers
    - create engineered features
    - build X and y
    - detect numeric and categorical columns

    Returns:
    - X
    - y
    - numeric_cols
    - categorical_cols
    """
    df = load_data(path)
    df = clip_feature_outliers(df)
    df = add_engineered_features(df)

    X, y = build_feature_dataframe(df)
    numeric_cols, categorical_cols = get_column_types(X)

    return X, y, numeric_cols, categorical_cols


def main() -> None:
    """Run the feature engineering pipeline and print a quick overview."""
    X, y, numeric_cols, categorical_cols = prepare_model_data()

    print("Feature matrix shape:", X.shape)
    print("Target shape:", y.shape)
    print("Number of numeric columns:", len(numeric_cols))
    print("Number of categorical columns:", len(categorical_cols))

    print("\nNumeric columns:")
    print(list(numeric_cols))

    print("\nCategorical columns:")
    print(list(categorical_cols))

    print("\nPreview of engineered dataset:")
    print(X.head())


if __name__ == "__main__":
    main()