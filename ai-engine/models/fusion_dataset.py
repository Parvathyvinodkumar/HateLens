
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SPLIT_DIR = PROJECT_ROOT / "dataset" / "processed"

RATIONALE_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "refined_rationales"
)


class HateLensDataset(Dataset):

    def __init__(
        self,
        dataframe,
        comment_tokenizer,
        rationale_tokenizer,
        comment_max_length=128,
        rationale_max_length=160
    ):

        self.labels = torch.tensor(
            dataframe["label"].astype(int).tolist(),
            dtype=torch.long
        )

        comments = dataframe["comment"].tolist()
        rationales = dataframe["refined_rationale"].tolist()

        self.comment_encodings = comment_tokenizer(
            comments,
            padding="max_length",
            truncation=True,
            max_length=comment_max_length,
            return_tensors="pt"
        )

        self.rationale_encodings = rationale_tokenizer(
            rationales,
            padding="max_length",
            truncation=True,
            max_length=rationale_max_length,
            return_tensors="pt"
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        return {
            "comment_input_ids":
                self.comment_encodings["input_ids"][index],

            "comment_attention_mask":
                self.comment_encodings["attention_mask"][index],

            "rationale_input_ids":
                self.rationale_encodings["input_ids"][index],

            "rationale_attention_mask":
                self.rationale_encodings["attention_mask"][index],

            "labels": self.labels[index]
        }


def load_fusion_dataset(
    split,
    comment_tokenizer,
    rationale_tokenizer,
    comment_max_length=128,
    rationale_max_length=160
):

    if split not in {"train", "validation", "test"}:
        raise ValueError(
            "split must be train, validation, or test"
        )

    original_path = SPLIT_DIR / f"{split}.csv"

    rationale_path = (
        RATIONALE_DIR / f"{split}_refined.csv"
    )

    if not original_path.exists():
        raise FileNotFoundError(
            f"Original split not found: {original_path}"
        )

    if not rationale_path.exists():
        raise FileNotFoundError(
            f"Refined rationale file not found: {rationale_path}"
        )

    original_df = pd.read_csv(original_path)

    rationale_df = pd.read_csv(rationale_path)

    required_original = {"comment", "label"}

    required_rationale = {"comment", "refined_rationale"}

    if not required_original.issubset(original_df.columns):
        raise ValueError(
            f"{original_path.name} must contain "
            f"{required_original}"
        )

    if not required_rationale.issubset(rationale_df.columns):
        raise ValueError(
            f"{rationale_path.name} must contain "
            f"{required_rationale}"
        )

    if original_df["comment"].isna().any():
        raise ValueError("Missing comments in original dataset.")

    if rationale_df["comment"].isna().any():
        raise ValueError("Missing comments in rationale dataset.")

    if original_df["comment"].duplicated().any():
        raise ValueError("Duplicate comments in original dataset.")

    if rationale_df["comment"].duplicated().any():
        raise ValueError("Duplicate comments in rationale dataset.")

    if rationale_df["refined_rationale"].isna().any():
        raise ValueError("Missing refined rationales.")

    rationale_df["refined_rationale"] = (
        rationale_df["refined_rationale"].astype(str).str.strip()
    )

    if (rationale_df["refined_rationale"] == "").any():
        raise ValueError("Empty refined rationales found.")

    # Keep labels exclusively from the original split.
    merged_df = original_df[["comment", "label"]].merge(
        rationale_df[["comment", "refined_rationale"]],
        on="comment",
        how="left",
        validate="one_to_one",
        indicator=True
    )

    unmatched = merged_df["_merge"] != "both"

    if unmatched.any():
        raise ValueError(
            f"{unmatched.sum()} comments have no matching rationale "
            f"in the {split} split."
        )

    merged_df = merged_df.drop(columns=["_merge"])

    if not merged_df["label"].isin([0, 1]).all():
        raise ValueError("Labels must contain only 0 and 1.")

    if len(merged_df) != len(original_df):
        raise ValueError("Dataset row count changed during alignment.")

    dataset = HateLensDataset(
        dataframe=merged_df,
        comment_tokenizer=comment_tokenizer,
        rationale_tokenizer=rationale_tokenizer,
        comment_max_length=comment_max_length,
        rationale_max_length=rationale_max_length
    )

    print(f"\n{split.upper()} DATASET")
    print("-" * 35)
    print("Total samples:", len(dataset))
    print("Non-hate samples:", int((dataset.labels == 0).sum()))
    print("Hate samples:", int((dataset.labels == 1).sum()))
    print("Comment-rationale alignment: PASSED")

    return dataset
