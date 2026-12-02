
from pathlib import Path
import pandas as pd

from src.config import DATA_PATH


def load_data():
    """
    Load the insurance dataset and validate its columns.
    """

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}\n"
            "Please place insurance.csv inside the data folder."
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "age",
        "sex",
        "bmi",
        "children",
        "smoker",
        "region",
        "charges"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")

    return df
