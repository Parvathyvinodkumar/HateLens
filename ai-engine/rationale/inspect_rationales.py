
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

RATIONAL_DIR = (
    BASE_DIR / "dataset" / "processed" / "rationales"
)

SPLITS = ["train", "validation", "test"]


def inspect_split(split):

    path = RATIONAL_DIR / f"{split}_rationales.csv"

    df = pd.read_csv(path)

    print("\n" + "=" * 65)
    print(f"{split.upper()} RATIONALE AUDIT")
    print("=" * 65)

    print("Total rows:", len(df))

    print("\nColumns:", df.columns.tolist())

    print("\nGeneration status:")
    print(df["generation_status"].value_counts(dropna=False))

    empty = df["rationale"].fillna("").str.strip().eq("")

    print("\nEmpty rationales:", empty.sum())

    print("Duplicate comments:", df["comment"].duplicated().sum())

    print(
        "Duplicate rationales:",
        df["rationale"].duplicated().sum()
    )

    print("\nSample explanations:")

    samples = df[
        df["rationale"].fillna("").str.strip().ne("")
    ].head(5)

    for index, row in samples.iterrows():

        print(f"\nExample {index + 1}")

        print("COMMENT:")
        print(row["comment"])

        print("\nRATIONALE:")
        print(row["rationale"])

        print("\nSTATUS:")
        print(row["generation_status"])

        print("-" * 65)


def main():

    for split in SPLITS:

        inspect_split(split)

    print("\nRATIONALE AUDIT COMPLETED.")


if __name__ == "__main__":

    main()
