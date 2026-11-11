
from pathlib import Path

import torch
from captum.attr import LayerIntegratedGradients
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# -------------------------------
# Configuration
# -------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "saved_models" / "distilbert_baseline"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LENGTH = 128

# -------------------------------
# Load trained model
# -------------------------------

print("Loading HateLens AI model...")

tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))

model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_PATH)
)

model.to(DEVICE)
model.eval()

print(f"Model loaded successfully on {DEVICE}")

# -------------------------------
# FastAPI application
# -------------------------------

app = FastAPI(
    title="HateLens AI API",
    description="Explainable hate speech detection API",
    version="1.0.0"
)

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class CommentRequest(BaseModel):
    comment: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Text comment to analyse"
    )


# -------------------------------
# Health check
# -------------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to HateLens AI",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "DistilBERT",
        "device": str(DEVICE)
    }


# -------------------------------
# Hate speech prediction
# -------------------------------

@app.post("/predict")
def predict(request: CommentRequest):

    comment = request.comment.strip()

    if not comment:
        raise HTTPException(
            status_code=400,
            detail="Comment cannot be empty"
        )

    try:
        inputs = tokenizer(
            comment,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            outputs = model(**inputs)
            probabilities = torch.softmax(
                outputs.logits,
                dim=1
            )[0]

        predicted_class = int(torch.argmax(probabilities).item())

        labels = {
            0: "Not Hate",
            1: "Hate"
        }

        return {
            "comment": comment,
            "prediction": labels[predicted_class],
            "predicted_class": predicted_class,
            "hate_probability": round(
                probabilities[1].item(), 4
            ),
            "not_hate_probability": round(
                probabilities[0].item(), 4
            ),
            "model": "DistilBERT"
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )



# -------------------------------
# Integrated Gradients Explainability
# -------------------------------

@app.post("/explain")
def explain(request: CommentRequest):

    comment = request.comment.strip()

    if not comment:
        raise HTTPException(
            status_code=400,
            detail="Comment cannot be empty"
        )

    try:
        inputs = tokenizer(
            comment,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH
        )

        input_ids = inputs["input_ids"].to(DEVICE)
        attention_mask = inputs["attention_mask"].to(DEVICE)

        # Preserve special tokens and replace ordinary
        # comment tokens with PAD for the baseline.
        baseline_ids = input_ids.clone()
        special_ids = set(tokenizer.all_special_ids)

        for position in range(input_ids.size(1)):
            token_id = int(input_ids[0, position].item())

            if (
                attention_mask[0, position].item() == 1
                and token_id not in special_ids
            ):
                baseline_ids[0, position] = tokenizer.pad_token_id

        # Forward function returns classification logits.
        def forward_func(ids, mask):
            return model(
                input_ids=ids,
                attention_mask=mask
            ).logits

        # DistilBERT embedding layer.
        layer_ig = LayerIntegratedGradients(
            forward_func,
            model.distilbert.embeddings
        )

        attributions, convergence_delta = layer_ig.attribute(
            inputs=input_ids,
            baselines=baseline_ids,
            additional_forward_args=(attention_mask,),
            target=1,
            n_steps=32,
            return_convergence_delta=True
        )

        # Sum embedding dimensions to obtain token scores.
        token_scores = attributions.sum(dim=-1).squeeze(0)

        tokens = tokenizer.convert_ids_to_tokens(
            input_ids.squeeze(0).tolist()
        )

        attention_values = attention_mask.squeeze(0).tolist()
        special_tokens = set(tokenizer.all_special_tokens)

        token_attributions = []

        for position, (token, score, attended) in enumerate(
            zip(
                tokens,
                token_scores.detach().cpu().tolist(),
                attention_values
            )
        ):
            if not attended or token in special_tokens:
                continue

            token_attributions.append({
                "position": position,
                "token": token,
                "attribution": round(float(score), 6),
                "absolute_attribution": round(abs(float(score)), 6)
            })

        with torch.no_grad():
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            ).logits

            probabilities = torch.softmax(logits, dim=1)[0]

        predicted_class = int(torch.argmax(probabilities).item())

        return {
            "comment": comment,
            "prediction": "Hate" if predicted_class == 1 else "Not Hate",
            "predicted_class": predicted_class,
            "hate_probability": round(probabilities[1].item(), 4),
            "not_hate_probability": round(probabilities[0].item(), 4),
            "model": "DistilBERT",
            "explanation_method": "Layer Integrated Gradients",
            "token_attributions": token_attributions,
            "convergence_delta": round(
                float(convergence_delta.detach().cpu().reshape(-1)[0].item()),
                6
            ),
            "integration_steps": 32
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
