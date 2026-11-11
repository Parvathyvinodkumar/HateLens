
import csv
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from collections import defaultdict

BASE = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE / "saved_models" / "distilbert_baseline"
DATASET = Path(__file__).resolve().parent / "fairness_samples.csv"
OUTPUT = Path(__file__).resolve().parent / "fairness_results.csv"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_PATH))
model.to(device)
model.eval()

groups = defaultdict(list)

with DATASET.open(encoding="utf-8") as file:
    for row in csv.DictReader(file):
        groups[(row["dimension"], row["group"])].append(row)

results = []

for (dimension, group), samples in sorted(groups.items()):
    predictions = []

    for sample in samples:
        inputs = tokenizer(
            sample["comment"],
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.no_grad():
            logits = model(**inputs).logits
            prediction = torch.argmax(logits, dim=1).item()

        predictions.append(prediction)

    false_positives = sum(predictions)
    total = len(predictions)
    fpr = false_positives / total if total else 0

    results.append({
        "dimension": dimension,
        "group": group,
        "samples": total,
        "false_positives": false_positives,
        "false_positive_rate": round(fpr, 4)
    })

with OUTPUT.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nHATELENS AI — FAIRNESS EVALUATION")
print("-" * 65)

for result in results:
    print(
        f'{result["dimension"]:12} | '
        f'{result["group"]:12} | '
        f'FPR: {result["false_positive_rate"]:.2%} | '
        f'{result["false_positives"]}/{result["samples"]}'
    )

print("-" * 65)
print(f"Results saved to: {OUTPUT}")
