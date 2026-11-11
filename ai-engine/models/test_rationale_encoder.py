
import torch
from transformers import AutoTokenizer
from rationale_encoder import RationaleEncoder


MODEL_NAME = "roberta-base"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Load encoder
encoder = RationaleEncoder(
    model_name=MODEL_NAME,
    freeze_encoder=False
)

encoder.eval()

# Example rationale
texts = [
    "The comment directly targets a group and advocates violence against its members.",
    "The comment expresses disagreement without explicitly targeting a protected group."
]

# Tokenize
inputs = tokenizer(
    texts,
    padding=True,
    truncation=True,
    max_length=160,
    return_tensors="pt"
)

# Generate embeddings
with torch.no_grad():
    embeddings = encoder(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"]
    )

print("Embedding shape:", embeddings.shape)
print("Hidden size:", encoder.hidden_size)
print("All values finite:", torch.isfinite(embeddings).all().item())
print("Encoder test completed.")
