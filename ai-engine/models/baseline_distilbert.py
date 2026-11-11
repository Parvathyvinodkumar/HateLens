
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

MODEL_NAME = "distilbert-base-uncased"

MAX_LENGTH = 128


class HateSpeechDataset(Dataset):

    def __init__(self, dataframe, tokenizer):

        self.texts = dataframe["comment"].astype(str).tolist()

        self.labels = dataframe["label"].astype(int).tolist()

        self.encodings = tokenizer(
            self.texts,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        return {
            "input_ids": self.encodings["input_ids"][index],
            "attention_mask": self.encodings["attention_mask"][index],
            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long
            )
        }


def load_tokenizer():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    return tokenizer


def build_model():

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2
    )

    return model
