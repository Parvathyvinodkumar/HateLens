
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from fusion_model import HateLensFusionModel
from fusion_dataset import load_fusion_dataset


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

COMMENT_MODEL = "distilbert-base-uncased"
RATIONALE_MODEL = "roberta-base"

BATCH_SIZE = 4
EPOCHS = 8
LEARNING_RATE = 1e-3
PATIENCE = 3

DEVICE = torch.device("cpu")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SAVE_DIR = PROJECT_ROOT / "saved_models" / "hateful_fusion"

SAVE_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = SAVE_DIR / "best_fusion_model.pt"
METRICS_PATH = SAVE_DIR / "fusion_metrics.json"


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

torch.manual_seed(42)
np.random.seed(42)

torch.set_num_threads(4)


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0
    predictions = []
    actual_labels = []

    with torch.no_grad():

        for batch in loader:

            comment_ids = batch["comment_input_ids"].to(DEVICE)
            comment_mask = batch["comment_attention_mask"].to(DEVICE)

            rationale_ids = batch["rationale_input_ids"].to(DEVICE)
            rationale_mask = batch["rationale_attention_mask"].to(DEVICE)

            labels = batch["labels"].to(DEVICE)

            logits = model(
                comment_input_ids=comment_ids,
                comment_attention_mask=comment_mask,
                rationale_input_ids=rationale_ids,
                rationale_attention_mask=rationale_mask
            )

            loss = criterion(logits, labels)

            total_loss += loss.item()

            predicted = torch.argmax(logits, dim=1)

            predictions.extend(predicted.cpu().tolist())
            actual_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / max(len(loader), 1)

    accuracy = accuracy_score(actual_labels, predictions)

    precision = precision_score(
        actual_labels,
        predictions,
        pos_label=1,
        zero_division=0
    )

    recall = recall_score(
        actual_labels,
        predictions,
        pos_label=1,
        zero_division=0
    )

    f1 = f1_score(
        actual_labels,
        predictions,
        pos_label=1,
        zero_division=0
    )

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predictions": predictions,
        "actual_labels": actual_labels
    }


# --------------------------------------------------
# MAIN TRAINING FUNCTION
# --------------------------------------------------

def main():

    print("=" * 55)
    print("HATELENS AI - RATIONALE FUSION MODEL TRAINING")
    print("=" * 55)

    print("\nDevice:", DEVICE)

    # ----------------------------------------------
    # Load tokenizers
    # ----------------------------------------------

    print("\nLoading tokenizers...")

    comment_tokenizer = AutoTokenizer.from_pretrained(
        COMMENT_MODEL
    )

    rationale_tokenizer = AutoTokenizer.from_pretrained(
        RATIONALE_MODEL
    )

    # ----------------------------------------------
    # Load datasets
    # ----------------------------------------------

    print("\nLoading datasets...")

    train_dataset = load_fusion_dataset(
        "train",
        comment_tokenizer,
        rationale_tokenizer
    )

    val_dataset = load_fusion_dataset(
        "validation",
        comment_tokenizer,
        rationale_tokenizer
    )

    test_dataset = load_fusion_dataset(
        "test",
        comment_tokenizer,
        rationale_tokenizer
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # ----------------------------------------------
    # Initialize model
    # ----------------------------------------------

    print("\nInitializing fusion model...")

    model = HateLensFusionModel(
        comment_model_name=COMMENT_MODEL,
        rationale_model_name=RATIONALE_MODEL,
        num_classes=2,
        dropout=0.3,
        freeze_comment_encoder=True,
        freeze_rationale_encoder=True
    ).to(DEVICE)

    # This first experiment uses frozen encoders.
    # Only the fusion classifier will be trained.
    trainable_parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", trainable_parameters)

    # ----------------------------------------------
    # Class weights
    # ----------------------------------------------

    labels = train_dataset.labels

    class_counts = torch.bincount(
        labels,
        minlength=2
    ).float()

    class_weights = len(labels) / (
        2.0 * class_counts.clamp(min=1)
    )

    class_weights = class_weights.to(DEVICE)

    print("\nClass counts:", class_counts.tolist())
    print("Class weights:", class_weights.tolist())

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01
    )

    # ----------------------------------------------
    # Training
    # ----------------------------------------------

    best_val_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    print("\nStarting training...")
    print("Frozen encoders: DistilBERT and RoBERTa")
    print("Trainable component: Fusion classifier")

    for epoch in range(EPOCHS):

        model.train()

        # Keep frozen encoders in evaluation mode.
        # This disables their dropout during feature extraction.
        model.comment_encoder.eval()
        model.rationale_encoder.eval()

        total_train_loss = 0

        for batch_index, batch in enumerate(train_loader):

            comment_ids = batch["comment_input_ids"].to(DEVICE)
            comment_mask = batch["comment_attention_mask"].to(DEVICE)

            rationale_ids = batch["rationale_input_ids"].to(DEVICE)
            rationale_mask = batch["rationale_attention_mask"].to(DEVICE)

            labels = batch["labels"].to(DEVICE)

            optimizer.zero_grad()

            logits = model(
                comment_input_ids=comment_ids,
                comment_attention_mask=comment_mask,
                rationale_input_ids=rationale_ids,
                rationale_attention_mask=rationale_mask
            )

            loss = criterion(logits, labels)

            loss.backward()

            optimizer.step()

            total_train_loss += loss.item()

            if (batch_index + 1) % 20 == 0:
                print(
                    f"Epoch {epoch + 1}/{EPOCHS} | "
                    f"Batch {batch_index + 1}/{len(train_loader)} | "
                    f"Loss: {loss.item():.4f}"
                )

        avg_train_loss = (
            total_train_loss / max(len(train_loader), 1)
        )

        # ------------------------------------------
        # Validation
        # ------------------------------------------

        val_results = evaluate(
            model,
            val_loader,
            criterion
        )

        print("\n" + "-" * 55)
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        print(f"Train Loss: {avg_train_loss:.4f}")
        print(f"Val Loss:   {val_results['loss']:.4f}")
        print(f"Val Accuracy:  {val_results['accuracy']:.4f}")
        print(f"Val Precision: {val_results['precision']:.4f}")
        print(f"Val Recall:    {val_results['recall']:.4f}")
        print(f"Val F1:        {val_results['f1']:.4f}")
        print("-" * 55)

        history.append({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "validation_loss": val_results["loss"],
            "validation_accuracy": val_results["accuracy"],
            "validation_precision": val_results["precision"],
            "validation_recall": val_results["recall"],
            "validation_f1": val_results["f1"]
        })

        # ------------------------------------------
        # Save best model
        # ------------------------------------------

        if val_results["f1"] > best_val_f1:

            best_val_f1 = val_results["f1"]
            best_epoch = epoch + 1
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": best_epoch,
                    "model_state_dict": model.state_dict(),
                    "validation_f1": best_val_f1,
                    "comment_model": COMMENT_MODEL,
                    "rationale_model": RATIONALE_MODEL,
                    "freeze_comment_encoder": True,
                    "freeze_rationale_encoder": True
                },
                BEST_MODEL_PATH
            )

            print("\nBest model saved:", BEST_MODEL_PATH)

        else:

            epochs_without_improvement += 1

            print(
                "No validation F1 improvement:",
                epochs_without_improvement
            )

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping triggered.")
            break

    # ----------------------------------------------
    # Load best checkpoint
    # ----------------------------------------------

    print("\nLoading best model...")

    checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("Best epoch:", checkpoint["epoch"])
    print("Best validation F1:", checkpoint["validation_f1"])

    # ----------------------------------------------
    # Final test evaluation
    # ----------------------------------------------

    print("\nEvaluating final model on TEST set...")

    test_results = evaluate(
        model,
        test_loader,
        criterion
    )

    print("\n" + "=" * 55)
    print("FINAL TEST RESULTS")
    print("=" * 55)

    print(f"Accuracy:  {test_results['accuracy']:.4f}")
    print(f"Precision: {test_results['precision']:.4f}")
    print(f"Recall:    {test_results['recall']:.4f}")
    print(f"F1 Score:  {test_results['f1']:.4f}")

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            test_results["actual_labels"],
            test_results["predictions"]
        )
    )

    print("\nClassification Report:")

    print(
        classification_report(
            test_results["actual_labels"],
            test_results["predictions"],
            target_names=["Non-hate", "Hate"],
            zero_division=0
        )
    )

    # ----------------------------------------------
    # Save metrics
    # ----------------------------------------------

    metrics = {
        "experiment": "Frozen DistilBERT + RoBERTa Fusion",
        "best_epoch": best_epoch,
        "best_validation_f1": best_val_f1,
        "test_accuracy": test_results["accuracy"],
        "test_precision": test_results["precision"],
        "test_recall": test_results["recall"],
        "test_f1": test_results["f1"],
        "confusion_matrix": confusion_matrix(
            test_results["actual_labels"],
            test_results["predictions"]
        ).tolist(),
        "training_history": history
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nModel saved:", BEST_MODEL_PATH)
    print("Metrics saved:", METRICS_PATH)

    print("\nFusion model training completed.")


if __name__ == "__main__":
    main()
