
import sys
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from explainability import integrated_gradients as ig


SELECTION_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "explainability_sample_selection.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "integrated_gradients"
)

SUMMARY_PATH = (
    OUTPUT_DIR
    / "explainability_evaluation_summary.csv"
)

INTEGRATION_STEPS = 128


# --------------------------------------------------
# LOAD SELECTED SAMPLES
# --------------------------------------------------

def load_selection():

    if not SELECTION_PATH.exists():
        raise FileNotFoundError(SELECTION_PATH)

    selection_df = pd.read_csv(SELECTION_PATH)

    required_columns = {
        "sample_index",
        "explainability_group"
    }

    if not required_columns.issubset(selection_df.columns):
        raise ValueError("Selection CSV is missing required columns.")

    if selection_df["sample_index"].duplicated().any():
        raise ValueError("Duplicate sample indices found.")

    if len(selection_df) != 20:
        raise ValueError(
            f"Expected 20 selected samples, found {len(selection_df)}."
        )

    return selection_df


# --------------------------------------------------
# CALCULATE ATTRIBUTION STATISTICS
# --------------------------------------------------

def calculate_statistics(results, category, sample_index):

    attributions = results["token_attributions"]

    positive = [
        item for item in attributions
        if item["attribution"] > 0
    ]

    negative = [
        item for item in attributions
        if item["attribution"] < 0
    ]

    top_positive = (
        max(positive, key=lambda x: x["attribution"])
        if positive else None
    )

    top_negative = (
        min(negative, key=lambda x: x["attribution"])
        if negative else None
    )

    absolute_sum = sum(
        item["absolute_attribution"]
        for item in attributions
    )

    return {
        "sample_index": sample_index,
        "category": category,
        "actual_label": results["actual_label"],
        "predicted_label": results["predicted_label"],
        "correct_prediction": (
            results["actual_label"] == results["predicted_label"]
        ),
        "hate_probability": results["hate_probability"],
        "integration_steps": results["integration_steps"],
        "convergence_delta": results["convergence_delta"],
        "absolute_convergence_delta": abs(
            results["convergence_delta"]
        ),
        "token_count": len(attributions),
        "positive_token_count": len(positive),
        "negative_token_count": len(negative),
        "positive_attribution_sum": sum(
            item["attribution"] for item in positive
        ),
        "negative_attribution_sum": sum(
            item["attribution"] for item in negative
        ),
        "absolute_attribution_sum": absolute_sum,
        "strongest_positive_token": (
            top_positive["token"] if top_positive else ""
        ),
        "strongest_positive_score": (
            top_positive["attribution"] if top_positive else 0.0
        ),
        "strongest_negative_token": (
            top_negative["token"] if top_negative else ""
        ),
        "strongest_negative_score": (
            top_negative["attribution"] if top_negative else 0.0
        )
    }


# --------------------------------------------------
# RUN BATCH EXPLAINABILITY
# --------------------------------------------------

def main():

    print("=" * 65)
    print("HATELENS AI - BATCH INTEGRATED GRADIENTS EVALUATION")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    selection_df = load_selection()

    print("\nSelected samples:", len(selection_df))
    print("Integration steps:", INTEGRATION_STEPS)

    # Load model and data only once.
    model = ig.load_fusion_model()

    comment_tokenizer, _ = ig.load_tokenizers()

    test_df = ig.load_test_data()

    if selection_df["sample_index"].min() < 0:
        raise ValueError("Negative sample index found.")

    if selection_df["sample_index"].max() >= len(test_df):
        raise IndexError("Selected sample index is out of range.")

    summary_results = []
    failed_samples = []

    print("\nStarting attribution analysis...\n")

    for _, selected in selection_df.iterrows():

        sample_index = int(selected["sample_index"])
        category = str(selected["explainability_group"])

        print("\n" + "-" * 65)
        print(
            f"Sample {sample_index} | "
            f"Category: {category}"
        )
        print("-" * 65)

        sample = test_df.iloc[sample_index]

        try:

            results = ig.calculate_attributions(
                model=model,
                comment_tokenizer=comment_tokenizer,
                sample=sample,
                steps=INTEGRATION_STEPS
            )

            # Verify that the prediction category matches
            # the independently generated prediction CSV.
            if results["actual_label"] != int(
                selected["actual_label"]
            ):
                raise ValueError("Actual label mismatch.")

            if results["predicted_label"] != int(
                selected["predicted_label"]
            ):
                raise ValueError("Predicted label mismatch.")

            ig.save_attributions(
                results,
                sample_index
            )

            ig.create_visualization(
                results,
                sample_index
            )

            statistics = calculate_statistics(
                results,
                category,
                sample_index
            )

            summary_results.append(statistics)

            print(
                f"Prediction: {results['predicted_label']} | "
                f"Hate probability: "
                f"{results['hate_probability']:.4f}"
            )

            print(
                f"Convergence delta: "
                f"{results['convergence_delta']:.8f}"
            )

            print("Sample completed successfully.")

        except Exception as error:

            print(
                f"ERROR processing sample {sample_index}: {error}"
            )

            failed_samples.append({
                "sample_index": sample_index,
                "category": category,
                "error": str(error)
            })

    # Save consolidated results.
    if summary_results:

        summary_df = pd.DataFrame(summary_results)

        summary_df.to_csv(
            SUMMARY_PATH,
            index=False,
            float_format="%.8f"
        )

        print("\nSummary saved:")
        print(SUMMARY_PATH)

        print("\nSUCCESSFUL SAMPLES BY CATEGORY")

        print(
            summary_df["category"]
            .value_counts()
            .reindex(["TP", "TN", "FP", "FN"], fill_value=0)
        )

    print("\n" + "=" * 65)
    print("BATCH EVALUATION FINISHED")
    print("=" * 65)

    print("Successful:", len(summary_results))
    print("Failed:", len(failed_samples))

    if failed_samples:

        print("\nFAILED SAMPLES")

        for failure in failed_samples:
            print(failure)

    if len(summary_results) != 20:
        print(
            "\nWARNING: Not all 20 samples completed. "
            "Review the errors before interpreting the results."
        )

    else:
        print(
            "\nAll 20 samples completed successfully."
        )


if __name__ == "__main__":
    main()
