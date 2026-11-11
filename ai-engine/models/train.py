
import json
import random
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import DataLoader
from torch.optim import AdamW

from transformers import get_linear_schedule_with_warmup

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from tqdm import tqdm

from baseline_distilbert import (
    HateSpeechDataset,
    load_tokenizer,
    build_model
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42

BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01

PATIENCE = 2

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "dataset" / "processed"

MODEL_DIR = BASE_DIR / "saved_models" / "distilbert_baseline"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA_DIR / "train.csv"
VAL_FILE = DATA_DIR / "validation.csv"
TEST_FILE = DATA_DIR / "test.csv"


# ==========================================
# 2. REPRODUCIBILITY
# ==========================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# ==========================================
# 3. DEVICE
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nUsing device:", DEVICE)


# ==========================================
# 4. LOAD DATASETS
# ==========================================

def load_data():

    train_df = pd.read_csv(TRAIN_FILE)
    val_df = pd.read_csv(VAL_FILE)
    test_df = pd.read_csv(TEST_FILE)

    required = {"comment", "label"}

    for name, dataframe in [
        ("Training", train_df),
        ("Validation", val_df),
        ("Testing", test_df)
    ]:

        if not required.issubset(dataframe.columns):
            raise ValueError(
                f"{name} dataset is missing required columns."
            )

        if dataframe.empty:
            raise ValueError(f"{name} dataset is empty.")

        if dataframe["label"].isna().any():
            raise ValueError(f"{name} dataset contains missing labels.")

        if not dataframe["label"].isin([0, 1]).all():
            raise ValueError(f"{name} dataset has invalid labels.")

    print("\nDataset sizes:")
    print("Training:", len(train_df))
    print("Validation:", len(val_df))
    print("Testing:", len(test_df))

    return train_df, val_df, test_df


# ==========================================
# 5. EVALUATION FUNCTION
# ==========================================

def evaluate(model, dataloader, criterion):

    model.eval()

    all_predictions = []
    all_labels = []

    total_loss = 0

    with torch.no_grad():

        for batch in dataloader:

            input_ids = batch["input_ids"].to(DEVICE)

            attention_mask = batch["attention_mask"].to(DEVICE)

            labels = batch["labels"].to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            logits = outputs.logits

            loss = criterion(logits, labels)

            total_loss += loss.item()

            predictions = torch.argmax(logits, dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    average_loss = total_loss / len(dataloader)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    return {
        "loss": average_loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predictions": all_predictions,
        "labels": all_labels
    }


# ==========================================
# 6. MAIN TRAINING FUNCTION
# ==========================================

def train():

    print("\nLoading ETHOS datasets...")

    train_df, val_df, test_df = load_data()

    print("\nLoading DistilBERT tokenizer...")

    tokenizer = load_tokenizer()

    train_dataset = HateSpeechDataset(
        train_df, tokenizer
    )

    val_dataset = HateSpeechDataset(
        val_df, tokenizer
    )

    test_dataset = HateSpeechDataset(
        test_df, tokenizer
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

    print("\nLoading DistilBERT model...")

    model = build_model()

    model.to(DEVICE)


    # ======================================
    # 7. CLASS WEIGHTS
    # ======================================

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1]),
        y=train_df["label"].values
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32
    ).to(DEVICE)

    print("\nClass weights:", class_weights)

    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights
    )


    # ======================================
    # 8. OPTIMIZER AND SCHEDULER
    # ======================================

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    total_steps = len(train_loader) * EPOCHS

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )


    # ======================================
    # 9. TRAINING LOOP
    # ======================================

    best_f1 = -1.0
    patience_counter = 0

    history = []

    for epoch in range(EPOCHS):

        print(f"\n========== EPOCH {epoch + 1}/{EPOCHS} ==========")

        model.train()

        total_train_loss = 0

        progress_bar = tqdm(
            train_loader,
            desc="Training"
        )

        for batch in progress_bar:

            optimizer.zero_grad()

            input_ids = batch["input_ids"].to(DEVICE)

            attention_mask = batch["attention_mask"].to(DEVICE)

            labels = batch["labels"].to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            logits = outputs.logits

            loss = criterion(logits, labels)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            scheduler.step()

            total_train_loss += loss.item()

            progress_bar.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        average_train_loss = (
            total_train_loss / len(train_loader)
        )


        # ==================================
        # 10. VALIDATION
        # ==================================

        val_results = evaluate(
            model,
            val_loader,
            criterion
        )

        print("\nTraining loss:", round(average_train_loss, 4))

        print("Validation loss:", round(val_results["loss"], 4))

        print("Validation accuracy:", round(val_results["accuracy"], 4))

        print("Validation precision:", round(val_results["precision"], 4))

        print("Validation recall:", round(val_results["recall"], 4))

        print("Validation F1:", round(val_results["f1"], 4))


        history.append({
            "epoch": epoch + 1,
            "train_loss": average_train_loss,
            "validation_loss": val_results["loss"],
            "validation_accuracy": val_results["accuracy"],
            "validation_precision": val_results["precision"],
            "validation_recall": val_results["recall"],
            "validation_f1": val_results["f1"]
        })


        # ==================================
        # 11. SAVE BEST MODEL
        # ==================================

        if val_results["f1"] > best_f1:

            best_f1 = val_results["f1"]

            patience_counter = 0

            print("\nNew best model found. Saving...")

            model.save_pretrained(MODEL_DIR)

            tokenizer.save_pretrained(MODEL_DIR)

        else:

            patience_counter += 1

            print(
                "\nNo validation F1 improvement.",
                "Patience:",
                patience_counter,
                "/",
                PATIENCE
            )

        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered.")

            break


    # ======================================
    # 12. SAVE TRAINING HISTORY
    # ======================================

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        MODEL_DIR / "training_history.csv",
        index=False
    )


    # ======================================
    # 13. LOAD BEST MODEL
    # ======================================

    print("\nLoading best saved model...")

    best_model = build_model()

    best_model = best_model.from_pretrained(MODEL_DIR)

    best_model.to(DEVICE)


    # ======================================
    # 14. FINAL TEST EVALUATION
    # ======================================

    print("\n========== FINAL TEST RESULTS ==========")

    test_results = evaluate(
        best_model,
        test_loader,
        criterion
    )

    print("\nTest loss:", round(test_results["loss"], 4))

    print("Test accuracy:", round(test_results["accuracy"], 4))

    print("Test precision:", round(test_results["precision"], 4))

    print("Test recall:", round(test_results["recall"], 4))

    print("Test F1:", round(test_results["f1"], 4))

    print("\nClassification Report:\n")

    report = classification_report(
        test_results["labels"],
        test_results["predictions"],
        target_names=["Non-hate", "Hate"],
        zero_division=0,
        output_dict=True
    )

    print(
        classification_report(
            test_results["labels"],
            test_results["predictions"],
            target_names=["Non-hate", "Hate"],
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        test_results["labels"],
        test_results["predictions"]
    )

    print("\nConfusion Matrix:\n", matrix)

    final_results = {
        "test_loss": test_results["loss"],
        "test_accuracy": test_results["accuracy"],
        "test_precision": test_results["precision"],
        "test_recall": test_results["recall"],
        "test_f1": test_results["f1"],
        "confusion_matrix": matrix.tolist(),
        "classification_report": report
    }

    with open(
        MODEL_DIR / "test_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_results,
            file,
            indent=4
        )

    print("\nModel and evaluation results saved in:")

    print(MODEL_DIR)

    print("\nSTAGE 2 TRAINING COMPLETED!")


if __name__ == "__main__":

    train()
