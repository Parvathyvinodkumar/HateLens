
import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from captum.attr import LayerIntegratedGradients
from transformers import AutoTokenizer


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "saved_models" / "hateful_fusion"
CHECKPOINT_PATH = MODEL_DIR / "best_fusion_model.pt"

DATA_DIR = PROJECT_ROOT / "dataset" / "processed"
RATIONALE_DIR = DATA_DIR / "refined_rationales"

OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "results" / "integrated_gradients"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COMMENT_MODEL = "distilbert-base-uncased"
RATIONALE_MODEL = "roberta-base"

COMMENT_MAX_LENGTH = 128
RATIONALE_MAX_LENGTH = 160

DEVICE = torch.device("cpu")

torch.set_num_threads(4)

# Allow imports from the models directory.
sys.path.insert(0, str(PROJECT_ROOT / "models"))

from fusion_model import HateLensFusionModel


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

def load_fusion_model():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Fusion checkpoint not found: {CHECKPOINT_PATH}"
        )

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
# LOAD TEST DATA
# --------------------------------------------------

def load_test_data():
    test_path = DATA_DIR / "test.csv"

    rationale_path = (
        RATIONALE_DIR / "test_refined.csv"
    )

    if not test_path.exists():
        raise FileNotFoundError(test_path)

    if not rationale_path.exists():
        raise FileNotFoundError(rationale_path)

    test_df = pd.read_csv(test_path)

    rationale_df = pd.read_csv(rationale_path)

    required_test_columns = {"comment", "label"}

    required_rationale_columns = {
        "comment",
        "refined_rationale"
    }

    if not required_test_columns.issubset(test_df.columns):
        raise ValueError(
            "Test dataset must contain comment and label columns."
        )

    if not required_rationale_columns.issubset(
        rationale_df.columns
    ):
        raise ValueError(
            "Refined rationale dataset must contain "
            "comment and refined_rationale columns."
        )

    merged_df = test_df.merge(
        rationale_df[["comment", "refined_rationale"]],
        on="comment",
        how="inner",
        validate="one_to_one"
    )

    if len(merged_df) != len(test_df):
        raise ValueError(
            "Test comments and refined rationales are not aligned."
        )

    if merged_df[
        ["comment", "refined_rationale", "label"]
    ].isnull().any().any():
        raise ValueError(
            "Missing values found in test data."
        )

    print("Test samples loaded:", len(merged_df))

    return merged_df


# --------------------------------------------------
# FORWARD FUNCTION FOR ATTRIBUTION
# --------------------------------------------------

def build_forward_function(model):
    """
    Computes fusion logits while accepting comment token IDs
    as the input to LayerIntegratedGradients.

    The rationale branch remains unchanged during attribution.
    """

    def forward_func(
        comment_input_ids,
        comment_attention_mask,
        rationale_input_ids,
        rationale_attention_mask
    ):

        logits = model(
            comment_input_ids=comment_input_ids,
            comment_attention_mask=comment_attention_mask,
            rationale_input_ids=rationale_input_ids,
            rationale_attention_mask=rationale_attention_mask
        )

        return logits

    return forward_func


# --------------------------------------------------
# INTEGRATED GRADIENTS
# --------------------------------------------------

def calculate_attributions(
    model,
    comment_tokenizer,
    sample,
    steps=32
):

    comment = str(sample["comment"])
    rationale = str(sample["refined_rationale"])

    actual_label = int(sample["label"])

    # Tokenize the original comment.
    comment_encoding = comment_tokenizer(
        comment,
        truncation=True,
        padding="max_length",
        max_length=COMMENT_MAX_LENGTH,
        return_tensors="pt"
    )

    comment_ids = comment_encoding["input_ids"].to(DEVICE)

    comment_mask = comment_encoding[
        "attention_mask"
    ].to(DEVICE)

    # Tokenize the fixed rationale.
    rationale_tokenizer = AutoTokenizer.from_pretrained(
        RATIONALE_MODEL
    )

    rationale_encoding = rationale_tokenizer(
        rationale,
        truncation=True,
        padding="max_length",
        max_length=RATIONALE_MAX_LENGTH,
        return_tensors="pt"
    )

    rationale_ids = rationale_encoding[
        "input_ids"
    ].to(DEVICE)

    rationale_mask = rationale_encoding[
        "attention_mask"
    ].to(DEVICE)

    # Baseline: retain special tokens and replace
    # actual comment tokens with PAD tokens.
    baseline_ids = comment_ids.clone()

    special_token_ids = set(
        comment_tokenizer.all_special_ids
    )

    for position in range(comment_ids.size(1)):
        token_id = int(comment_ids[0, position].item())

        if comment_mask[0, position].item() == 0:
            continue

        if token_id not in special_token_ids:
            baseline_ids[0, position] = (
                comment_tokenizer.pad_token_id
            )

    # Build the forward function.
    forward_func = build_forward_function(model)

    # Attribute the output of DistilBERT's embedding layer.
    layer_ig = LayerIntegratedGradients(
        forward_func,
        model.comment_encoder.embeddings
    )

    print("\nCalculating Integrated Gradients...")
    print("Integration steps:", steps)

    attributions, convergence_delta = layer_ig.attribute(
        inputs=comment_ids,
        baselines=baseline_ids,
        additional_forward_args=(
            comment_mask,
            rationale_ids,
            rationale_mask
        ),
        target=1,
        n_steps=steps,
        return_convergence_delta=True
    )

    # Sum embedding-dimension contributions to obtain
    # one signed attribution score per token.
    token_attributions = (
        attributions.sum(dim=-1).squeeze(0)
    )

    token_ids = comment_ids.squeeze(0).tolist()

    attention_values = comment_mask.squeeze(0).tolist()

    tokens = comment_tokenizer.convert_ids_to_tokens(
        token_ids
    )

    special_tokens = set(
        comment_tokenizer.all_special_tokens
    )

    token_results = []

    for position, (token, score, attended) in enumerate(
        zip(
            tokens,
            token_attributions.detach().cpu().tolist(),
            attention_values
        )
    ):

        if attended == 0:
            continue

        if token in special_tokens:
            continue

        token_results.append({
            "position": position,
            "token": token,
            "attribution": float(score),
            "absolute_attribution": abs(float(score))
        })

    # Calculate prediction using the original input.
    with torch.no_grad():
        logits = model(
            comment_input_ids=comment_ids,
            comment_attention_mask=comment_mask,
            rationale_input_ids=rationale_ids,
            rationale_attention_mask=rationale_mask
        )

        probabilities = torch.softmax(logits, dim=1)

        predicted_label = int(
            torch.argmax(probabilities, dim=1).item()
        )

        hate_probability = float(
            probabilities[0, 1].item()
        )

    delta = float(
        convergence_delta.detach().cpu().reshape(-1)[0].item()
    )

    return {
        "comment": comment,
        "rationale": rationale,
        "actual_label": actual_label,
        "predicted_label": predicted_label,
        "hate_probability": hate_probability,
        "token_attributions": token_results,
        "convergence_delta": delta,
        "integration_steps": steps
    }


# --------------------------------------------------
# SAVE ATTRIBUTION RESULTS
# --------------------------------------------------

def save_attributions(results, sample_index):

    sample_name = f"test_sample_{sample_index:03d}"

    # Token-level CSV.
    token_df = pd.DataFrame(
        results["token_attributions"]
    )

    csv_path = OUTPUT_DIR / f"{sample_name}_attributions.csv"

    token_df.to_csv(
        csv_path,
        index=False,
        float_format="%.8f"
    )

    # Complete explanation metadata.
    metadata = {
        "sample_index": sample_index,
        "comment": results["comment"],
        "refined_rationale": results["rationale"],
        "actual_label": results["actual_label"],
        "predicted_label": results["predicted_label"],
        "hate_probability": results["hate_probability"],
        "integration_steps": results["integration_steps"],
        "convergence_delta": results["convergence_delta"],
        "attribution_scope": (
            "Comment branch only; rationale branch held fixed."
        )
    }

    json_path = OUTPUT_DIR / f"{sample_name}_explanation.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nAttributions saved:", csv_path)
    print("Explanation metadata saved:", json_path)


# --------------------------------------------------
# TOKEN ATTRIBUTION VISUALIZATION
# --------------------------------------------------

def create_visualization(results, sample_index):

    token_results = results["token_attributions"]

    if not token_results:
        print("No valid tokens available for visualization.")
        return

    # Display the 20 tokens with the largest absolute
    # attribution values.
    top_tokens = sorted(
        token_results,
        key=lambda item: item["absolute_attribution"],
        reverse=True
    )[:20]

    # Restore their original text order.
    top_tokens.sort(key=lambda item: item["position"])

    labels = [
        item["token"] for item in top_tokens
    ]

    values = [
        item["attribution"] for item in top_tokens
    ]

    bar_colors = [
        "firebrick" if value > 0 else "steelblue"
        for value in values
    ]

    figure_height = max(5, len(labels) * 0.35)

    plt.figure(figsize=(11, figure_height))

    positions = np.arange(len(labels))

    plt.barh(
        positions,
        values,
        color=bar_colors
    )

    plt.yticks(positions, labels)
    plt.axvline(0, color="black", linewidth=0.8)

    plt.xlabel(
        "Signed Integrated Gradients attribution"
    )

    plt.ylabel("Comment tokens")

    plt.title(
        f"HateLens AI - Token Attribution "
        f"(Test Sample {sample_index})"
    )

    plt.gca().invert_yaxis()

    plt.grid(
        axis="x",
        linestyle="--",
        alpha=0.35
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR /
        f"test_sample_{sample_index:03d}_attribution.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Attribution visualization saved:", output_path)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="HateLens AI Integrated Gradients"
    )

    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Index of the test sample to explain."
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=32,
        help="Number of integration steps."
    )

    args = parser.parse_args()

    if args.steps < 2:
        raise ValueError("Integration steps must be at least 2.")

    print("=" * 60)
    print("HATELENS AI - INTEGRATED GRADIENTS EXPLAINABILITY")
    print("=" * 60)

    model = load_fusion_model()

    comment_tokenizer, _ = load_tokenizers()

    test_df = load_test_data()

    if args.index < 0 or args.index >= len(test_df):
        raise IndexError(
            f"Sample index must be between 0 and {len(test_df) - 1}."
        )

    sample = test_df.iloc[args.index]

    print("\nSelected test sample:", args.index)
    print("Comment:", sample["comment"])
    print("Actual label:", int(sample["label"]))

    results = calculate_attributions(
        model=model,
        comment_tokenizer=comment_tokenizer,
        sample=sample,
        steps=args.steps
    )

    print("\nPREDICTION")
    print("-" * 45)

    label_names = {
        0: "Non-hate",
        1: "Hate"
    }

    print(
        "Actual label:",
        label_names[results["actual_label"]]
    )

    print(
        "Predicted label:",
        label_names[results["predicted_label"]]
    )

    print(
        f"Hate probability: "
        f"{results['hate_probability']:.4f}"
    )

    print(
        f"Convergence delta: "
        f"{results['convergence_delta']:.8f}"
    )

    print("\nTOP TOKEN ATTRIBUTIONS")
    print("-" * 45)

    top_tokens = sorted(
        results["token_attributions"],
        key=lambda item: item["absolute_attribution"],
        reverse=True
    )[:15]

    for item in top_tokens:
        direction = (
            "SUPPORTS HATE"
            if item["attribution"] > 0
            else "OPPOSES HATE"
        )

        print(
            f"{item['token']:20s} "
            f"{item['attribution']:+.6f} "
            f"{direction}"
        )

    save_attributions(results, args.index)

    create_visualization(results, args.index)

    print("\nIntegrated Gradients completed.")
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
