
import torch
import torch.nn as nn
from transformers import AutoModel


class CommentOnlyModel(nn.Module):
    """
    Comment-only hate speech classifier.

    Uses:
        DistilBERT encoder
        Mean pooling
        Trainable classification head

    Input:
        comment_input_ids
        comment_attention_mask

    Output:
        Two logits:
            0 = Non-hate
            1 = Hate
    """

    def __init__(
        self,
        model_name="distilbert-base-uncased",
        num_classes=2,
        freeze_encoder=True,
        dropout=0.3
    ):
        super().__init__()

        self.model_name = model_name

        # Load pretrained DistilBERT encoder
        self.distilbert = AutoModel.from_pretrained(
            model_name
        )

        self.hidden_size = (
            self.distilbert.config.hidden_size
        )

        # Optionally freeze encoder
        if freeze_encoder:

            for parameter in self.distilbert.parameters():
                parameter.requires_grad = False

        # Classification head
        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Sequential(

            nn.Linear(self.hidden_size, 256),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(256, 128),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(128, num_classes)
        )

    def forward(
        self,
        comment_input_ids,
        comment_attention_mask
    ):

        # Extract contextual token embeddings
        outputs = self.distilbert(
            input_ids=comment_input_ids,
            attention_mask=comment_attention_mask
        )

        token_embeddings = outputs.last_hidden_state

        # Mask padding tokens
        expanded_mask = (
            comment_attention_mask
            .unsqueeze(-1)
            .expand(token_embeddings.size())
            .float()
        )

        masked_embeddings = (
            token_embeddings * expanded_mask
        )

        # Mean pooling
        summed_embeddings = masked_embeddings.sum(
            dim=1
        )

        token_counts = expanded_mask.sum(
            dim=1
        ).clamp(min=1e-9)

        comment_embeddings = (
            summed_embeddings / token_counts
        )

        # Classification
        comment_embeddings = self.dropout(
            comment_embeddings
        )

        logits = self.classifier(
            comment_embeddings
        )

        return logits
