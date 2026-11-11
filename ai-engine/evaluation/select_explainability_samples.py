
from pathlib import Path
import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "fusion_test_predictions.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "results"
    / "explainability_sample_selection.csv"
)

SAMPLES_PER_CATEGORY = 5
RANDOM_SEED = 42

CATEGORY_ORDER = ["TP", "TN", "FP", "FN"]


# --------------------------------------------------
# LOAD PREDICTIONS
# --------------------------------------------------

def load_predictions():

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(PREDICTIONS_PATH)

    df = pd.read_csv(PREDICTIONS_PATH)

    required_columns = {
        "sample_index",
        "comment",
        "actual_label",
        "predicted_label",
        "hate_probability",
        "prediction_category"
    }

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Prediction CSV is missing required columns."
        )

    if len(df) != 125:
        raise ValueError(
            f"Expected 125 test samples, found {len(df)}."
        )

    if df["sample_index"].duplicated().any():
        raise ValueError("Duplicate sample indices detected.")

    return df


# --------------------------------------------------
# SELECT SAMPLES
# --------------------------------------------------

def select_samples(df):

    selected_groups = []

    print("\nEXPLAINABILITY SAMPLE SELECTION")
    print("=" * 50)

    for category in CATEGORY_ORDER:

        group = df[
            df["prediction_category"] == category
        ]

        if group.empty:
            print(f"{category}: No samples available.")
            continue

        selected_count = min(
            SAMPLES_PER_CATEGORY,
            len(group)
        )

        selected = group.sample(
            n=selected_count,
            random_state=RANDOM_SEED
        ).copy()

        selected["explainability_group"] = category

        selected_groups.append(selected)

        print(
            f"{category}: "
            f"{selected_count}/{len(group)} selected"
        )

    if not selected_groups:
        raise ValueError("No samples selected.")

    result = pd.concat(
        selected_groups,
        ignore_index=True
    )

    result["explainability_order"] = range(1, len(result) + 1)

    result = result[
        [
            "explainability_order",
            "sample_index",
            "explainability_group",
            "comment",
            "actual_label",
            "predicted_label",
            "hate_probability",
            "prediction_category"
        ]
    ]

    return result


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

def main():

    predictions = load_predictions()

    selected = select_samples(predictions)

    selected.to_csv(
        OUTPUT_PATH,
        index=False,
        float_format="%.8f"
    )

    print("\nTOTAL SELECTED:", len(selected))

    print("\nSELECTED CATEGORY COUNTS")
    print(
        selected["explainability_group"]
        .value_counts()
        .reindex(CATEGORY_ORDER, fill_value=0)
    )

    print("\nSaved selection:")
    print(OUTPUT_PATH)

    print("\nSelected sample indices:")
    print(
        selected[
            ["sample_index", "explainability_group"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
