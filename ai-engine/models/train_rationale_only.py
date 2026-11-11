
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from rationale_only_model import RationaleOnlyModel
from fusion_dataset import load_fusion_dataset

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "saved_models" / "rationale_only"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = MODEL_DIR / "best_rationale_only_model.pt"

METRICS_PATH = MODEL_DIR / "rationale_only_metrics.json"

MODEL_NAME = "roberta-base"
COMMENT_MODEL_NAME = "distilbert-base-uncased"

MAX_LENGTH = 160

BATCH_SIZE = 4
EPOCHS = 8

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.01

PATIENCE = 3

RANDOM_SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nUsing device:", DEVICE)


# ============================================================
# DATASET LOADING
# ============================================================

def load_datasets():

    print("\nLoading tokenizers...")

    rationale_tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    # Required by the existing FusionDataset interface.
    # Comment tensors will not be used by this experiment.
    comment_tokenizer = AutoTokenizer.from_pretrained(
        COMMENT_MODEL_NAME
    )

    print("\nLoading datasets...")

    train_dataset = load_fusion_dataset(
        split="train",
        comment_tokenizer=comment_tokenizer,
        rationale_tokenizer=rationale_tokenizer,
        rationale_max_length=MAX_LENGTH
    )

    validation_dataset = load_fusion_dataset(
        split="validation",
        comment_tokenizer=comment_tokenizer,
        rationale_tokenizer=rationale_tokenizer,
        rationale_max_length=MAX_LENGTH
    )

    test_dataset = load_fusion_dataset(
        split="test",
        comment_tokenizer=comment_tokenizer,
        rationale_tokenizer=rationale_tokenizer,
        rationale_max_length=MAX_LENGTH
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_dataset, train_loader, validation_loader, test_loader


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(dataset):

    labels = dataset.labels

    class_counts = torch.bincount(
        labels,
        minlength=2
    ).float()

    total_samples = class_counts.sum()

    weights = total_samples / (
        2.0 * class_counts.clamp(min=1)
    )

    print("\nClass distribution:")
    print("Non-hate:", int(class_counts[0]))
    print("Hate:", int(class_counts[1]))

    print("\nClass weights:", weights.tolist())

    return weights.to(DEVICE)


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    # Keep the frozen encoder in evaluation mode.
    model.roberta.eval()

    total_loss = 0.0

    for batch in loader:

        rationale_input_ids = batch[
            "rationale_input_ids"
        ].to(DEVICE)

        rationale_attention_mask = batch[
            "rationale_attention_mask"
        ].to(DEVICE)

        labels = batch["labels"].to(DEVICE)

        optimizer.zero_grad()

        logits = model(
            rationale_input_ids=rationale_input_ids,
            rationale_attention_mask=rationale_attention_mask
        )

        loss = criterion(logits, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate(model, loader, criterion=None):

    model.eval()

    total_loss = 0.0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for batch in loader:

            rationale_input_ids = batch[
                "rationale_input_ids"
            ].to(DEVICE)

            rationale_attention_mask = batch[
                "rationale_attention_mask"
            ].to(DEVICE)

            labels = batch["labels"].to(DEVICE)

            logits = model(
                rationale_input_ids=rationale_input_ids,
                rationale_attention_mask=rationale_attention_mask
            )

            if criterion is not None:

                loss = criterion(logits, labels)

                total_loss += loss.item()

            predictions = torch.argmax(
                logits,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

    metrics = {

        "accuracy": accuracy_score(
            all_labels,
            all_predictions
        ),

        "precision": precision_score(
            all_labels,
            all_predictions,
            pos_label=1,
            zero_division=0
        ),

        "recall": recall_score(
            all_labels,
            all_predictions,
            pos_label=1,
            zero_division=0
        ),

        "f1": f1_score(
            all_labels,
            all_predictions,
            pos_label=1,
            zero_division=0
        ),

        "confusion_matrix": confusion_matrix(
            all_labels,
            all_predictions,
            labels=[0, 1]
        ).tolist(),

        "classification_report": classification_report(
            all_labels,
            all_predictions,
            labels=[0, 1],
            target_names=["Non-hate", "Hate"],
            zero_division=0,
            output_dict=True
        )
    }

    if criterion is not None:

        metrics["loss"] = total_loss / len(loader)

    return metrics


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    set_seed(RANDOM_SEED)

    print("\n" + "=" * 60)
    print("HATELENS AI - EXPERIMENT B")
    print("RATIONALE-ONLY ROBERTA CLASSIFIER")
    print("=" * 60)

    # Load data
    train_dataset, train_loader, validation_loader, test_loader = (
        load_datasets()
    )

    # Initialize model
    print("\nInitializing RationaleOnlyModel...")

    model = RationaleOnlyModel(
        model_name=MODEL_NAME,
        num_classes=2,
        freeze_encoder=True
    ).to(DEVICE)

    # Verify frozen encoder
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("\nModel parameters:")
    print("Total parameters:", total_parameters)
    print("Trainable parameters:", trainable_parameters)

    if any(
        parameter.requires_grad
        for parameter in model.roberta.parameters()
    ):
        raise RuntimeError(
            "RoBERTa encoder is not completely frozen."
        )

    # Class-weighted loss
    class_weights = calculate_class_weights(
        train_dataset
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # Optimize classifier only
    optimizer = torch.optim.AdamW(
        filter(
            lambda parameter: parameter.requires_grad,
            model.parameters()
        ),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # Early stopping
    best_val_f1 = -1.0

    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    print("\nStarting training...")

    for epoch in range(1, EPOCHS + 1):

        print("\n" + "-" * 50)
        print(f"EPOCH {epoch}/{EPOCHS}")
        print("-" * 50)

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_metrics = evaluate(
            model,
            validation_loader,
            criterion
        )

        print(f"Training Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_metrics['loss']:.4f}")
        print(f"Validation Accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Validation Precision: {val_metrics['precision']:.4f}")
        print(f"Validation Recall: {val_metrics['recall']:.4f}")
        print(f"Validation Hate F1: {val_metrics['f1']:.4f}")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_metrics["loss"],
            "validation_accuracy": val_metrics["accuracy"],
            "validation_precision": val_metrics["precision"],
            "validation_recall": val_metrics["recall"],
            "validation_f1": val_metrics["f1"]
        })

        # Save best model using validation F1
        if val_metrics["f1"] > best_val_f1:

            best_val_f1 = val_metrics["f1"]

            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                CHECKPOINT_PATH
            )

            print("\nBest model checkpoint saved.")

        else:

            epochs_without_improvement += 1

            print(
                "\nNo validation F1 improvement:",
                epochs_without_improvement,
                "/",
                PATIENCE
            )

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping triggered.")

            break

    # ========================================================
    # LOAD BEST CHECKPOINT
    # ========================================================

    print("\nLoading best checkpoint...")

    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    print("Best epoch:", best_epoch)
    print(f"Best validation F1: {best_val_f1:.4f}")

    # ========================================================
    # FINAL TEST EVALUATION
    # ========================================================

    print("\n" + "=" * 60)
    print("FINAL TEST EVALUATION")
    print("=" * 60)

    test_metrics = evaluate(
        model,
        test_loader,
        criterion
    )

    print(f"\nTest Loss: {test_metrics['loss']:.4f}")
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test Precision: {test_metrics['precision']:.4f}")
    print(f"Test Recall: {test_metrics['recall']:.4f}")
    print(f"Test Hate F1: {test_metrics['f1']:.4f}")

    print("\nConfusion Matrix:")

    print(
        np.array(test_metrics["confusion_matrix"])
    )

    print("\nClassification Report:")

    print(
        classification_report(
            # Reconstruct from the report values for display
            # using the saved report below instead.
            [0, 1],
            [0, 1],
            target_names=["Non-hate", "Hate"]
        )
        if False else
        json.dumps(
            test_metrics["classification_report"],
            indent=4
        )
    )

    # ========================================================
    # SAVE METRICS
    # ========================================================

    results = {

        "experiment": "B - Rationale-only RoBERTa",

        "model": MODEL_NAME,

        "encoder_frozen": True,

        "best_epoch": best_epoch,

        "best_validation_f1": best_val_f1,

        "training_configuration": {
            "batch_size": BATCH_SIZE,
            "epochs_requested": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "early_stopping_patience": PATIENCE,
            "max_length": MAX_LENGTH,
            "random_seed": RANDOM_SEED
        },

        "history": history,

        "test_metrics": test_metrics
    }

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\nModel saved at:")
    print(CHECKPOINT_PATH)

    print("\nMetrics saved at:")
    print(METRICS_PATH)

    print("\n" + "=" * 60)
    print("EXPERIMENT B TRAINING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":

    main()
