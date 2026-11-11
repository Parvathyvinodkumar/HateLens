
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "saved_models"
OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# EXPERIMENT CONFIGURATION
# --------------------------------------------------

EXPERIMENTS = {
    "A - Fine-tuned DistilBERT": {
        "path": MODEL_DIR / "distilbert_baseline" / "test_results.json",
        "format": "baseline"
    },
    "B - Rationale-only RoBERTa": {
        "path": MODEL_DIR / "rationale_only" / "rationale_only_metrics.json",
        "format": "nested"
    },
    "C - Comment-only DistilBERT": {
        "path": MODEL_DIR / "comment_only" / "comment_only_metrics.json",
        "format": "nested"
    },
    "D - Comment + Rationale Fusion": {
        "path": MODEL_DIR / "hateful_fusion" / "fusion_metrics.json",
        "format": "flat"
    }
}


# --------------------------------------------------
# LOAD AND NORMALIZE METRICS
# --------------------------------------------------

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Metrics file not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def extract_metrics(experiment_name, config):
    data = load_json(config["path"])

    if config["format"] == "baseline":
        metrics = {
            "accuracy": data["test_accuracy"],
            "precision": data["test_precision"],
            "recall": data["test_recall"],
            "f1": data["test_f1"],
            "loss": data["test_loss"],
            "confusion_matrix": data["confusion_matrix"]
        }

    elif config["format"] == "nested":
        test = data["test_metrics"]

        metrics = {
            "accuracy": test["accuracy"],
            "precision": test["precision"],
            "recall": test["recall"],
            "f1": test["f1"],
            "loss": test["loss"],
            "confusion_matrix": test["confusion_matrix"]
        }

    elif config["format"] == "flat":
        metrics = {
            "accuracy": data["test_accuracy"],
            "precision": data["test_precision"],
            "recall": data["test_recall"],
            "f1": data["test_f1"],
            "loss": None,
            "confusion_matrix": data["confusion_matrix"]
        }

    else:
        raise ValueError(f"Unknown metrics format: {config['format']}")

    return {
        "experiment": experiment_name,
        **metrics
    }


# --------------------------------------------------
# BUILD COMPARISON DATA
# --------------------------------------------------

def build_comparison():
    results = []

    for name, config in EXPERIMENTS.items():
        result = extract_metrics(name, config)
        results.append(result)

    return results


# --------------------------------------------------
# SAVE CSV
# --------------------------------------------------

def save_comparison_csv(results):
    rows = []

    for result in results:
        rows.append({
            "Experiment": result["experiment"],
            "Accuracy": result["accuracy"],
            "Hate Precision": result["precision"],
            "Hate Recall": result["recall"],
            "Hate F1": result["f1"],
            "Test Loss": (
                result["loss"]
                if result["loss"] is not None
                else "N/A"
            )
        })

    dataframe = pd.DataFrame(rows)

    csv_path = OUTPUT_DIR / "model_comparison.csv"
    dataframe.to_csv(csv_path, index=False, float_format="%.6f")

    print(f"\nCSV saved: {csv_path}")

    return dataframe


# --------------------------------------------------
# METRIC COMPARISON CHART
# --------------------------------------------------

def create_metric_chart(dataframe):
    metrics = [
        "Accuracy",
        "Hate Precision",
        "Hate Recall",
        "Hate F1"
    ]

    labels = dataframe["Experiment"].tolist()

    x_positions = range(len(labels))
    bar_width = 0.19

    plt.figure(figsize=(13, 7))

    for index, metric in enumerate(metrics):
        values = dataframe[metric].tolist()

        positions = [
            x + (index - 1.5) * bar_width
            for x in x_positions
        ]

        bars = plt.bar(
            positions,
            values,
            bar_width,
            label=metric
        )

        plt.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
            fontsize=8
        )

    plt.xticks(
        list(x_positions),
        labels,
        rotation=15,
        ha="right"
    )

    plt.ylabel("Score")
    plt.xlabel("Experiment")
    plt.title("HateLens AI - Model Performance Comparison")
    plt.ylim(0, 1.12)
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()

    output_path = OUTPUT_DIR / "metric_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Metric chart saved: {output_path}")


# --------------------------------------------------
# HATE F1 COMPARISON
# --------------------------------------------------

def create_f1_chart(dataframe):
    labels = dataframe["Experiment"].tolist()
    values = dataframe["Hate F1"].tolist()

    plt.figure(figsize=(10, 6))

    bars = plt.bar(labels, values)

    plt.bar_label(
        bars,
        labels=[f"{value * 100:.2f}%" for value in values],
        padding=4
    )

    plt.ylabel("Hate-class F1 score")
    plt.xlabel("Experiment")
    plt.title("HateLens AI - Hate-class F1 Comparison")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=15, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()

    output_path = OUTPUT_DIR / "hate_f1_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"F1 chart saved: {output_path}")


# --------------------------------------------------
# CONFUSION MATRIX VISUALIZATION
# --------------------------------------------------

def create_confusion_matrix_chart(results):
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)

    axes = axes.flatten()

    for index, result in enumerate(results):
        matrix = result["confusion_matrix"]
        axis = axes[index]

        image = axis.imshow(matrix, cmap="Blues")

        axis.set_title(result["experiment"])
        axis.set_xlabel("Predicted label")
        axis.set_ylabel("Actual label")

        axis.set_xticks([0, 1])
        axis.set_yticks([0, 1])

        axis.set_xticklabels(["Non-hate", "Hate"])
        axis.set_yticklabels(["Non-hate", "Hate"])

        for row in range(2):
            for column in range(2):
                axis.text(
                    column,
                    row,
                    str(matrix[row][column]),
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=12
                )

    fig.colorbar(image, ax=axes.tolist(), shrink=0.8)
    fig.suptitle("HateLens AI - Confusion Matrix Comparison", fontsize=15)

    output_path = OUTPUT_DIR / "confusion_matrices.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Confusion matrices saved: {output_path}")


# --------------------------------------------------
# PAIRWISE F1 DIFFERENCES
# --------------------------------------------------

def calculate_f1_differences(results):
    lines = []

    lines.append("PAIRWISE HATE-CLASS F1 DIFFERENCES")
    lines.append("-" * 45)

    for first_index in range(len(results)):
        for second_index in range(first_index + 1, len(results)):
            first = results[first_index]
            second = results[second_index]

            difference = first["f1"] - second["f1"]

            if difference > 0:
                statement = (
                    f"{first['experiment']} outperformed "
                    f"{second['experiment']} by "
                    f"{difference * 100:.2f} percentage points."
                )
            elif difference < 0:
                statement = (
                    f"{second['experiment']} outperformed "
                    f"{first['experiment']} by "
                    f"{abs(difference) * 100:.2f} percentage points."
                )
            else:
                statement = (
                    f"{first['experiment']} and "
                    f"{second['experiment']} achieved equal F1."
                )

            lines.append(statement)

    return lines


# --------------------------------------------------
# RESEARCH SUMMARY
# --------------------------------------------------

def generate_summary(results, dataframe):
    best_f1 = max(results, key=lambda item: item["f1"])
    best_recall = max(results, key=lambda item: item["recall"])
    best_accuracy = max(results, key=lambda item: item["accuracy"])

    fusion = next(
        item for item in results
        if item["experiment"].startswith("D")
    )

    rationale = next(
        item for item in results
        if item["experiment"].startswith("B")
    )

    comment = next(
        item for item in results
        if item["experiment"].startswith("C")
    )

    fusion_vs_rationale = (
        fusion["f1"] - rationale["f1"]
    ) * 100

    fusion_vs_comment = (
        fusion["f1"] - comment["f1"]
    ) * 100

    lines = [
        "# HateLens AI - Experimental Comparison",
        "",
        "## 1. Test-set performance",
        "",
        "| Experiment | Accuracy | Hate Precision | Hate Recall | Hate F1 |",
        "|---|---:|---:|---:|---:|"
    ]

    for _, row in dataframe.iterrows():
        lines.append(
            f"| {row['Experiment']} "
            f"| {row['Accuracy']:.4f} "
            f"| {row['Hate Precision']:.4f} "
            f"| {row['Hate Recall']:.4f} "
            f"| {row['Hate F1']:.4f} |"
        )

    lines.extend([
        "",
        "## 2. Best-performing experiments",
        "",
        f"- Highest test accuracy: **{best_accuracy['experiment']}** "
        f"({best_accuracy['accuracy']:.4f}).",
        f"- Highest hate-class precision/recall balance (F1): "
        f"**{best_f1['experiment']}** ({best_f1['f1']:.4f}).",
        f"- Highest hate-class recall: **{best_recall['experiment']}** "
        f"({best_recall['recall']:.4f}).",
        "",
        "## 3. Fusion analysis",
        "",
        f"- Fusion versus rationale-only: "
        f"{fusion_vs_rationale:+.2f} percentage points in hate-class F1.",
        f"- Fusion versus comment-only: "
        f"{fusion_vs_comment:+.2f} percentage points in hate-class F1.",
        "",
        "The fusion model combines comment and generated-rationale "
        "representations. Its results should be interpreted as evidence "
        "of predictive complementarity under the current experimental "
        "setup, not proof that generated rationales are faithful explanations.",
        "",
        "## 4. Pairwise F1 differences",
        ""
    ])

    lines.extend(calculate_f1_differences(results))

    lines.extend([
        "",
        "## 5. Methodological limitations",
        "",
        "- All experiments use the same reported test split of 125 samples.",
        "- The ETHOS dataset contains 998 samples, so results may be "
        "sensitive to the selected split.",
        "- The rationale branch uses model-generated pseudo-rationales; "
        "these are not human-annotated ground-truth explanations.",
        "- The fusion classifier has a larger input representation and "
        "classifier capacity than either single-branch classifier. "
        "Therefore, the ablation is not perfectly parameter-matched.",
        "- The reported results use one random seed and do not establish "
        "statistical significance.",
        "- The fine-tuned DistilBERT baseline remains an important "
        "benchmark; fusion should not be claimed to outperform it.",
        "",
        "## 6. Interpretation",
        "",
        "The fine-tuned DistilBERT baseline achieves the strongest "
        "overall hate-class F1 in this evaluation. The fusion model "
        "outperforms both frozen single-branch experiments, suggesting "
        "that comment and rationale representations may provide "
        "complementary predictive signals. However, the fusion model "
        "does not surpass the fine-tuned baseline.",
        "",
        "Further experiments with multiple random seeds, matched "
        "classifier capacity, and human evaluation of rationale "
        "faithfulness are required for stronger conclusions."
    ])

    summary_path = OUTPUT_DIR / "comparison_summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Research summary saved: {summary_path}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    print("\nHateLens AI - Model Comparison")
    print("=" * 45)

    results = build_comparison()

    dataframe = save_comparison_csv(results)

    create_metric_chart(dataframe)
    create_f1_chart(dataframe)
    create_confusion_matrix_chart(results)

    generate_summary(results, dataframe)

    print("\nFINAL TEST RESULTS")
    print("=" * 70)
    print(dataframe.to_string(index=False))

    print("\nAll comparison outputs generated successfully.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
