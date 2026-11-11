
import sys
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "saved_models" / "hateful_fusion"
CHECKPOINT_PATH = MODEL_DIR / "best_fusion_model.pt"

DATA_DIR = PROJECT_ROOT / "dataset" / "processed"
RATIONALE_DIR = DATA_DIR / "refined_rationales"

OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "fusion_test_predictions.csv"

COMMENT_MODEL = "distilbert-base-uncased"
RATIONALE_MODEL = "roberta-base"

COMMENT_MAX_LENGTH = 128
RATIONALE_MAX_LENGTH = 160

BATCH_SIZE = 8
DEVICE = torch.device("cpu")

torch.set_num_threads(4)

sys.path.insert(0, str(PROJECT_ROOT / "models"))

from fusion_model import HateLensFusionModel


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

def load_fusion_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    print("\nLoading fusion model...")

    model = HateLensFusionModel(
        comment_model_name=COMMENT_MODEL,
        rationale_model_name=RATIONALE_MODEL,
        num_classes=2,
        dropout=0.3,
        freeze_comment_encoder=True,
        freeze_rationale_encoder=True
    ).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Checkpoint loaded successfully.")
    print("Best epoch:", checkpoint["epoch"])
    print("Validation F1:", checkpoint["validation_f1"])

    return model


# --------------------------------------------------
# LOAD TOKENIZERS
# --------------------------------------------------

def load_tokenizers():

    print("\nLoading tokenizers...")

    comment_tokenizer = AutoTokenizer.from_pretrained(
        COMMENT_MODEL
    )

    rationale_tokenizer = AutoTokenizer.from_pretrained(
        RATIONALE_MODEL
    )

    return comment_tokenizer, rationale_tokenizer


# --------------------------------------------------
# LOAD AND ALIGN TEST DATA
# --------------------------------------------------

def load_test_data():

    test_path = DATA_DIR / "test.csv"
    rationale_path = RATIONALE_DIR / "test_refined.csv"

    if not test_path.exists():
        raise FileNotFoundError(test_path)

    if not rationale_path.exists():
        raise FileNotFoundError(rationale_path)

    test_df = pd.read_csv(test_path)
    rationale_df = pd.read_csv(rationale_path)

    required_test = {"comment", "label"}
    required_rationale = {"comment", "refined_rationale"}

    if not required_test.issubset(test_df.columns):
        raise ValueError("Required test columns are missing.")

    if not required_rationale.issubset(rationale_df.columns):
        raise ValueError("Required rationale columns are missing.")

    merged_df = test_df.merge(
        rationale_df[["comment", "refined_rationale"]],
        on="comment",
        how="inner",
        validate="one_to_one"
    )

    if len(merged_df) != len(test_df):
        raise ValueError(
            "Test comments and rationales are not aligned."
        )

    if merged_df[
        ["comment", "refined_rationale", "label"]
    ].isnull().any().any():
        raise ValueError("Missing values found in test data.")

    if not set(merged_df["label"].astype(int).unique()).issubset({0, 1}):
        raise ValueError("Labels must be binary: 0 or 1.")

    merged_df = merged_df.reset_index(drop=True)

    print("\nTest samples loaded:", len(merged_df))

    return merged_df


# --------------------------------------------------
# GENERATE PREDICTIONS
# --------------------------------------------------

def generate_predictions(
    model,
    comment_tokenizer,
    rationale_tokenizer,
    test_df
):

    results = []

    print("\nGenerating fusion predictions...")

    for start in range(0, len(test_df), BATCH_SIZE):

        end = min(start + BATCH_SIZE, len(test_df))

        batch_df = test_df.iloc[start:end]

        comments = batch_df["comment"].astype(str).tolist()

        rationales = (
            batch_df["refined_rationale"].astype(str).tolist()
        )

        comment_encoding = comment_tokenizer(
            comments,
            truncation=True,
            padding="max_length",
            max_length=COMMENT_MAX_LENGTH,
            return_tensors="pt"
        )

        rationale_encoding = rationale_tokenizer(
            rationales,
            truncation=True,
            padding="max_length",
            max_length=RATIONALE_MAX_LENGTH,
            return_tensors="pt"
        )

        with torch.no_grad():

            logits = model(
                comment_input_ids=comment_encoding[
                    "input_ids"
                ].to(DEVICE),

                comment_attention_mask=comment_encoding[
                    "attention_mask"
                ].to(DEVICE),

                rationale_input_ids=rationale_encoding[
                    "input_ids"
                ].to(DEVICE),

                rationale_attention_mask=rationale_encoding[
                    "attention_mask"
                ].to(DEVICE)
            )

            probabilities = torch.softmax(logits, dim=1)

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

        predictions = predictions.cpu().tolist()
        probabilities = probabilities.cpu().tolist()

        for local_index, (_, sample) in enumerate(
            batch_df.iterrows()
        ):

            actual = int(sample["label"])
            predicted = int(predictions[local_index])

            hate_probability = float(
                probabilities[local_index][1]
            )

            if actual == 1 and predicted == 1:
                category = "TP"

            elif actual == 0 and predicted == 0:
                category = "TN"

            elif actual == 0 and predicted == 1:
                category = "FP"

            else:
                category = "FN"

            results.append({
                "sample_index": start + local_index,
                "comment": sample["comment"],
                "actual_label": actual,
                "predicted_label": predicted,
                "non_hate_probability": float(
                    probabilities[local_index][0]
                ),
                "hate_probability": hate_probability,
                "prediction_category": category,
                "correct_prediction": actual == predicted
            })

        print(
            f"Processed {end}/{len(test_df)} samples"
        )

    return pd.DataFrame(results)


# --------------------------------------------------
# SAVE AND SUMMARIZE RESULTS
# --------------------------------------------------

def save_results(predictions_df):

    predictions_df.to_csv(
        OUTPUT_PATH,
        index=False,
        float_format="%.8f"
    )

    print("\nPrediction results saved:")
    print(OUTPUT_PATH)

    print("\nCONFUSION MATRIX COUNTS")
    print("------------------------------")

    counts = (
        predictions_df["prediction_category"]
        .value_counts()
        .reindex(["TP", "TN", "FP", "FN"], fill_value=0)
    )

    for category, count in counts.items():
        print(f"{category}: {count}")

    accuracy = predictions_df[
        "correct_prediction"
    ].mean()

    print("\nOverall accuracy:", f"{accuracy:.4f}")

    print("\nPREDICTION DISTRIBUTION")
    print("------------------------------")

    print(
        predictions_df["predicted_label"]
        .value_counts()
        .sort_index()
        .rename(index={0: "Non-hate", 1: "Hate"})
    )

    print("\nAll predictions generated successfully.")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 60)
    print("HATELENS AI - TEST SET PREDICTION ANALYSIS")
    print("=" * 60)

    model = load_fusion_model()

    comment_tokenizer, rationale_tokenizer = (
        load_tokenizers()
    )

    test_df = load_test_data()

    predictions_df = generate_predictions(
        model,
        comment_tokenizer,
        rationale_tokenizer,
        test_df
    )

    save_results(predictions_df)


if __name__ == "__main__":
    main()
