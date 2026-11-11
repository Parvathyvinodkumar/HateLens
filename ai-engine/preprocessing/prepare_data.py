
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

# ---------------------------------
# 1. File paths
# ---------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = BASE_DIR / "dataset" / "raw" / "Ethos_Dataset_Binary.csv"

OUTPUT_DIR = BASE_DIR / "dataset" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------
# 2. Load ETHOS dataset
# ---------------------------------

df = pd.read_csv(INPUT_FILE, sep=";")

print("Original dataset shape:", df.shape)
print("Columns:", df.columns.tolist())


# ---------------------------------
# 3. Validate dataset
# ---------------------------------

required_columns = {"comment", "isHate"}

if not required_columns.issubset(df.columns):
    raise ValueError("Required ETHOS columns are missing.")

df = df.dropna(subset=["comment", "isHate"]).copy()

df["comment"] = df["comment"].astype(str).str.strip()
df["isHate"] = pd.to_numeric(df["isHate"], errors="coerce")

df = df.dropna(subset=["isHate"])
df = df[df["comment"] != ""]

# Preserve the original text.
# Do not remove punctuation, emojis or important words.


# ---------------------------------
# 4. Convert soft scores to labels
# ---------------------------------

# 1 = Hate speech
# 0 = Non-hate speech

df["label"] = (df["isHate"] >= 0.5).astype(int)

# Keep original score for further analysis.
df["original_score"] = df["isHate"]

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nOriginal score distribution:")
print(df["original_score"].describe())

print("\nBorderline samples:", (df["isHate"] == 0.5).sum())


# ---------------------------------
# 5. Remove duplicate comments
# ---------------------------------

df = df.drop_duplicates(subset=["comment"]).reset_index(drop=True)


# ---------------------------------
# 6. Stratified train/validation/test
# ---------------------------------

# 75% training
# 12.5% validation
# 12.5% testing

train_df, temp_df = train_test_split(
    df,
    test_size=0.25,
    random_state=42,
    stratify=df["label"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["label"]
)


# ---------------------------------
# 7. Save processed datasets
# ---------------------------------

columns = ["comment", "label", "original_score"]

train_df[columns].to_csv(
    OUTPUT_DIR / "train.csv",
    index=False
)

val_df[columns].to_csv(
    OUTPUT_DIR / "validation.csv",
    index=False
)

test_df[columns].to_csv(
    OUTPUT_DIR / "test.csv",
    index=False
)


# ---------------------------------
# 8. Print final report
# ---------------------------------

print("\n========== DATASET REPORT ==========")

print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))
print("Testing samples:", len(test_df))

print("\nTraining distribution:")
print(train_df["label"].value_counts())

print("\nValidation distribution:")
print(val_df["label"].value_counts())

print("\nTesting distribution:")
print(test_df["label"].value_counts())

print("\nFiles saved successfully!")
