
import torch
import torch.nn as nn
from transformers import AutoModel

from rationale_encoder import RationaleEncoder


class HateLensFusionModel(nn.Module):
    """
    Combines:
    1. DistilBERT embeddings from the original comment.
    2. RoBERTa embeddings from the refined rationale.
    3. An MLP classifier for binary hate-speech detection.
    """

    def __init__(
        self,
        comment_model_name="distilbert-base-uncased",
        rationale_model_name="roberta-base",
        num_classes=2,
        dropout=0.3,
        freeze_comment_encoder=False,
        freeze_rationale_encoder=False
    ):
        super().__init__()

        # Original comment encoder: DistilBERT
        self.comment_encoder = AutoModel.from_pretrained(
            comment_model_name
        )

        self.comment_hidden_size = (
            self.comment_encoder.config.hidden_size
        )

        # Rationale encoder: RoBERTa
        self.rationale_encoder = RationaleEncoder(
            model_name=rationale_model_name,
            freeze_encoder=freeze_rationale_encoder
        )

        self.rationale_hidden_size = (
            self.rationale_encoder.hidden_size
        )

        # Optionally freeze DistilBERT
        if freeze_comment_encoder:
            for parameter in self.comment_encoder.parameters():
                parameter.requires_grad = False

        # Combined embedding dimensions
        combined_size = (
            self.comment_hidden_size +
            self.rationale_hidden_size
        )

        # Fusion classifier
        self.classifier = nn.Sequential(
            nn.Linear(combined_size, 512),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(0.2),

            nn.Linear(128, num_classes)
        )

    @staticmethod
    def masked_mean_pooling(token_embeddings, attention_mask):
        """
        Computes mean pooling while ignoring padding tokens.
        """

        mask = attention_mask.unsqueeze(-1).float()

        masked_embeddings = token_embeddings * mask

        summed_embeddings = masked_embeddings.sum(dim=1)

        token_counts = mask.sum(dim=1).clamp(min=1e-9)

        return summed_embeddings / token_counts

    def forward(
        self,
        comment_input_ids,
        comment_attention_mask,
        rationale_input_ids,
        rationale_attention_mask
    ):

        # Encode original comment using DistilBERT
        comment_outputs = self.comment_encoder(
            input_ids=comment_input_ids,
            attention_mask=comment_attention_mask
        )

        comment_embeddings = self.masked_mean_pooling(
            comment_outputs.last_hidden_state,
            comment_attention_mask
        )

        # Encode refined rationale using RoBERTa
        rationale_embeddings = self.rationale_encoder(
            input_ids=rationale_input_ids,
            attention_mask=rationale_attention_mask
        )

        # Concatenate both representations
        combined_embeddings = torch.cat(
            [comment_embeddings, rationale_embeddings],
            dim=1
        )

        # Predict class logits
        logits = self.classifier(combined_embeddings)

        return logits
