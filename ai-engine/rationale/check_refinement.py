from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
REFINED_DIR = BASE_DIR / "dataset" / "processed" / "refined_rationales"

splits = ["train", "validation", "test"]

for split in splits:
    path = REFINED_DIR / f"{split}_refined.csv"
    df = pd.read_csv(path)

    print(f"\n{'=' * 50}")
    print(f"{split.upper()}")

    print("Rows:", len(df))
    print("Empty comments:", df["comment"].isna().sum())
    print("Empty original rationales:", df["original_rationale"].isna().sum())
    print("Empty refined rationales:", df["refined_rationale"].isna().sum())

    print("\nRefinement status:")
    print(df["refinement_status"].value_counts(dropna=False))

    print("\nDuplicate comments:", df["comment"].duplicated().sum())
    print(
        "Duplicate refined rationales:",
        df["refined_rationale"].duplicated().sum()
    )

    print(
        "Very short rationales (< 10 characters):",
        (df["refined_rationale"].fillna("").str.len() < 10).sum()
    )

print("\nIntegrity check completed.")