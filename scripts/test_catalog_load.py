from pathlib import Path
import pandas as pd

# 1. Point to the data/ folder
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# 2. Point to shl_catalog.csv inside data/
CATALOG_PATH = DATA_DIR / "shl_catalog.csv"


def main():
    # 3. Read the CSV
    df = pd.read_csv(CATALOG_PATH)

    # 4. Print column names
    print("Columns:", df.columns.tolist())

    # 5. Print how many rows
    print("Number of rows:", len(df))

    # 6. Print the first 5 rows
    print(df.head())


if __name__ == "__main__":
    main()
