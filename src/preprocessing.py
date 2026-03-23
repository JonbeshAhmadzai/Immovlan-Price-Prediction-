"""
Geographic preprocessing pipeline for the Immovlan price prediction project.

This script:
- Loads the cleaned dataset
- Removes extreme price outliers
- Geocodes unique zip codes to obtain latitude and longitude
- Computes distances to Brussels, Antwerp, and Ghent
- Saves the enriched dataset for machine learning

Inputs:
- Data/immovlan_dataset_cleaned.csv

Outputs:
- Data/zip_coordinates.csv
- Data/immovlan_dataset_with_coordinates.csv
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from geopy.distance import geodesic
from geopy.geocoders import Nominatim

# ===============================
# PATHS
# ===============================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Data"

INPUT_PATH = DATA_DIR / "immovlan_dataset_cleaned.csv"
ZIP_COORDS_PATH = DATA_DIR / "zip_coordinates.csv"
OUTPUT_PATH = DATA_DIR / "immovlan_dataset_with_coordinates.csv"

# ===============================
# CONFIG
# ===============================
PRICE_THRESHOLD = 2_000_000
GEOCODER_USER_AGENT = "immovlan_ml_project"
GEOCODER_DELAY_SECONDS = 1

BRUSSELS_COORDS = (50.8503, 4.3517)
ANTWERP_COORDS = (51.2194, 4.4025)
GHENT_COORDS = (51.0543, 3.7174)


def load_data(path: Path) -> pd.DataFrame:
    """Load the cleaned dataset."""
    return pd.read_csv(path)


def filter_price_outliers(df: pd.DataFrame, max_price: int) -> pd.DataFrame:
    """Remove properties with price above the chosen threshold."""
    print("Shape before price filtering:", df.shape)
    print("Max price before filtering:", df["Price"].max())

    filtered_df = df[df["Price"] <= max_price].copy()

    print("Shape after price filtering:", filtered_df.shape)
    print("Max price after filtering:", filtered_df["Price"].max())

    return filtered_df


def get_coordinates(
    zip_code: str,
    geolocator: Nominatim,
) -> tuple[float | None, float | None]:
    """Get latitude and longitude for a Belgian zip code."""
    try:
        location = geolocator.geocode(f"{zip_code}, Belgium")
        if location:
            return location.latitude, location.longitude
    except Exception:
        return None, None

    return None, None


def build_zip_coordinates_table(
    zip_codes: np.ndarray,
    geolocator: Nominatim,
    delay_seconds: float,
) -> pd.DataFrame:
    """Geocode unique zip codes and return a lookup table."""
    zip_coords = []

    for zip_code in zip_codes:
        lat, lon = get_coordinates(zip_code, geolocator)
        zip_coords.append(
            {
                "Zip Code": zip_code,
                "latitude": lat,
                "longitude": lon,
            }
        )
        time.sleep(delay_seconds)

    zip_coords_df = pd.DataFrame(zip_coords)

    print("\nZip coordinates shape:", zip_coords_df.shape)
    print(zip_coords_df.isna().sum())

    return zip_coords_df


def compute_distance(
    row: pd.Series,
    city_coords: tuple[float, float],
) -> float:
    """Compute geodesic distance between a property and a city center."""
    if pd.isna(row["latitude"]) or pd.isna(row["longitude"]):
        return np.nan

    property_coords = (row["latitude"], row["longitude"])
    return geodesic(property_coords, city_coords).km


def add_distance_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add distance-to-city features to the dataset."""
    df["dist_brussels"] = df.apply(
        lambda row: compute_distance(row, BRUSSELS_COORDS),
        axis=1,
    )
    df["dist_antwerp"] = df.apply(
        lambda row: compute_distance(row, ANTWERP_COORDS),
        axis=1,
    )
    df["dist_ghent"] = df.apply(
        lambda row: compute_distance(row, GHENT_COORDS),
        axis=1,
    )

    print("\nDistance feature summary:")
    print(
        df[
            [
                "dist_brussels",
                "dist_antwerp",
                "dist_ghent",
            ]
        ].describe()
    )

    print("\nMissing values in geo features:")
    print(
        df[
            [
                "latitude",
                "longitude",
                "dist_brussels",
                "dist_antwerp",
                "dist_ghent",
            ]
        ].isna().sum()
    )

    return df


def main() -> None:
    """Run the full geographic preprocessing pipeline."""
    print("Loading cleaned dataset...")
    df = load_data(INPUT_PATH)

    print("\nFiltering extreme price outliers...")
    df = filter_price_outliers(df, PRICE_THRESHOLD)

    print("\nInitializing geocoder...")
    geolocator = Nominatim(user_agent=GEOCODER_USER_AGENT)

    print("\nGetting unique zip codes...")
    zip_codes = df["Zip Code"].unique()
    print("Number of unique zip codes:", len(zip_codes))

    print("\nBuilding zip code coordinate table...")
    zip_coords_df = build_zip_coordinates_table(
        zip_codes=zip_codes,
        geolocator=geolocator,
        delay_seconds=GEOCODER_DELAY_SECONDS,
    )

    print(f"\nSaving zip coordinate table to: {ZIP_COORDS_PATH}")
    zip_coords_df.to_csv(ZIP_COORDS_PATH, index=False)

    print("\nMerging coordinates into dataset...")
    df_with_coords = df.merge(zip_coords_df, on="Zip Code", how="left")

    print("\nMissing coordinates after merge:")
    print(df_with_coords[["latitude", "longitude"]].isna().sum())

    print("\nAdding distance-to-city features...")
    df_with_coords = add_distance_features(df_with_coords)

    print(f"\nSaving final dataset to: {OUTPUT_PATH}")
    df_with_coords.to_csv(OUTPUT_PATH, index=False)

    print("\nPreprocessing completed successfully.")
    print("Final shape:", df_with_coords.shape)


if __name__ == "__main__":
    main()