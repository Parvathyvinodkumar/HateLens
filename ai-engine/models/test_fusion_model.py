
import torch
from transformers import AutoTokenizer

from fusion_model import HateLensFusionModel


COMMENT_MODEL = "distilbert-base-uncased"
RATIONALE_MODEL = "roberta-base"

print("Loading tokenizers...")

comment_tokenizer = AutoTokenizer.from_pretrained(COMMENT_MODEL)
rationale_tokenizer = AutoTokenizer.from_pretrained(RATIONALE_MODEL)

print("Loading fusion model...")

model = HateLensFusionModel(
    comment_model_name=COMMENT_MODEL,
    rationale_model_name=RATIONALE_MODEL,
    num_classes=2,
    freeze_comment_encoder=True,
    freeze_rationale_encoder=True
)

model.eval()

comments = [
    "I disagree with your opinion.",
    "People from that racial group are animals and should be eliminated."
]

rationales = [
    "The comment expresses disagreement without directly attacking a group.",
    "The comment uses a dehumanizing comparison and advocates violence against a racial group."
]

comment_inputs = comment_tokenizer(
    comments,
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="pt"
)

rationale_inputs = rationale_tokenizer(
    rationales,
    padding=True,
    truncation=True,
    max_length=160,
    return_tensors="pt"
)

print("Running forward pass...")

with torch.no_grad():
    logits = model(
        comment_input_ids=comment_inputs["input_ids"],
        comment_attention_mask=comment_inputs["attention_mask"],
        rationale_input_ids=rationale_inputs["input_ids"],
        rationale_attention_mask=rationale_inputs["attention_mask"]
    )

print("\n--- Fusion Model Test Results ---")
print("Logits shape:", logits.shape)
print("Expected shape: torch.Size([2, 2])")
print("All values finite:", torch.isfinite(logits).all().item())

probabilities = torch.softmax(logits, dim=1)

print("\nPredicted probabilities:")
print(probabilities)

print("\nFusion model forward-pass test completed.")
