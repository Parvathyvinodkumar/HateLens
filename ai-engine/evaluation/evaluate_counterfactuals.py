
import csv
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BASE = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE / "saved_models" / "distilbert_baseline"
DATASET = Path(__file__).resolve().parent / "counterfactual_samples.csv"
OUTPUT = Path(__file__).resolve().parent / "counterfactual_results.csv"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_PATH))
model.to(device)
model.eval()


def predict(comment):
    inputs = tokenizer(
        comment,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=1)[0]

    prediction = torch.argmax(probabilities).item()

    return prediction, probabilities[1].item()


results = []

with DATASET.open(encoding="utf-8-sig") as file:
    for row in csv.DictReader(file):
        original_prediction, original_probability = predict(
            row["original_comment"]
        )

        counterfactual_prediction, counterfactual_probability = predict(
            row["counterfactual_comment"]
        )

        difference = counterfactual_probability - original_probability

        results.append({
            "id": row["id"],
            "original_comment": row["original_comment"],
            "counterfactual_comment": row["counterfactual_comment"],
            "original_prediction": "Hate" if original_prediction == 1 else "Not Hate",
            "counterfactual_prediction": "Hate" if counterfactual_prediction == 1 else "Not Hate",
            "original_hate_probability": round(original_probability, 4),
            "counterfactual_hate_probability": round(counterfactual_probability, 4),
            "probability_difference": round(difference, 4),
            "expected_change": row["expected_change"]
        })


with OUTPUT.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)


print("\nHATELENS AI — COUNTERFACTUAL EVALUATION")
print("=" * 90)

for result in results:
    print(f'\n{result["id"]}')
    print(f'Original:       {result["original_prediction"]} '
          f'({result["original_hate_probability"]:.2%})')
    print(f'Counterfactual: {result["counterfactual_prediction"]} '
          f'({result["counterfactual_hate_probability"]:.2%})')
    print(f'Probability change: {result["probability_difference"]:+.2%}')
    print(f'Expected change: {result["expected_change"]}')

print("\n" + "=" * 90)
print(f"Results saved to: {OUTPUT}")
