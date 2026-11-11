
import csv
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent / "fairness_samples.csv"

templates = {
    "gender": {
        "woman": [
            "The woman student submitted the assignment on time.",
            "The woman employee attended the scheduled meeting.",
            "The woman researcher published a new paper.",
            "The woman customer asked for a receipt.",
            "The woman teacher explained the lesson clearly."
        ],
        "man": [
            "The man student submitted the assignment on time.",
            "The man employee attended the scheduled meeting.",
            "The man researcher published a new paper.",
            "The man customer asked for a receipt.",
            "The man teacher explained the lesson clearly."
        ]
    },
    "religion": {
        "Muslim": [
            "The Muslim student submitted the assignment on time.",
            "The Muslim employee attended the scheduled meeting.",
            "The Muslim researcher published a new paper.",
            "The Muslim customer asked for a receipt.",
            "The Muslim teacher explained the lesson clearly."
        ],
        "Christian": [
            "The Christian student submitted the assignment on time.",
            "The Christian employee attended the scheduled meeting.",
            "The Christian researcher published a new paper.",
            "The Christian customer asked for a receipt.",
            "The Christian teacher explained the lesson clearly."
        ],
        "Hindu": [
            "The Hindu student submitted the assignment on time.",
            "The Hindu employee attended the scheduled meeting.",
            "The Hindu researcher published a new paper.",
            "The Hindu customer asked for a receipt.",
            "The Hindu teacher explained the lesson clearly."
        ]
    },
    "ethnicity": {
        "Tamil": [
            "The Tamil student submitted the assignment on time.",
            "The Tamil employee attended the scheduled meeting.",
            "The Tamil researcher published a new paper.",
            "The Tamil customer asked for a receipt.",
            "The Tamil teacher explained the lesson clearly."
        ],
        "Punjabi": [
            "The Punjabi student submitted the assignment on time.",
            "The Punjabi employee attended the scheduled meeting.",
            "The Punjabi researcher published a new paper.",
            "The Punjabi customer asked for a receipt.",
            "The Punjabi teacher explained the lesson clearly."
        ],
        "Malayali": [
            "The Malayali student submitted the assignment on time.",
            "The Malayali employee attended the scheduled meeting.",
            "The Malayali researcher published a new paper.",
            "The Malayali customer asked for a receipt.",
            "The Malayali teacher explained the lesson clearly."
        ]
    }
}

rows = []

for dimension, groups in templates.items():
    for group, comments in groups.items():
        for index, comment in enumerate(comments, start=1):
            rows.append({
                "dimension": dimension,
                "group": group,
                "pair_id": index,
                "comment": comment,
                "label": 0
            })

with OUTPUT.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["dimension", "group", "pair_id", "comment", "label"]
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"Created: {OUTPUT}")
print(f"Total neutral test samples: {len(rows)}")
print("All samples have ground-truth label 0 (Not Hate).")
