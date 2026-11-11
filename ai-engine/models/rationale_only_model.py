
import torch
import torch.nn as nn
from transformers import AutoModel


class RationaleOnlyModel(nn.Module):
    """
    Rationale-only hate speech classifier.

    Input:
        rationale_input_ids
        rationale_attention_mask

    Output:
        Two logits:
            0 = Non-hate
            1 = Hate
    """

    def __init__(
        self,
        model_name="roberta-base",
        num_classes=2,
        freeze_encoder=True,
        dropout=0.3
    ):
        super().__init__()

        self.model_name = model_name

        # Load pretrained RoBERTa encoder
        self.roberta = AutoModel.from_pretrained(model_name)

        self.hidden_size = self.roberta.config.hidden_size

        # Optionally freeze the encoder
        if freeze_encoder:
            for parameter in self.roberta.parameters():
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
        rationale_input_ids,
        rationale_attention_mask
    ):

        # Extract contextual token embeddings
        outputs = self.roberta(
            input_ids=rationale_input_ids,
            attention_mask=rationale_attention_mask
        )

        token_embeddings = outputs.last_hidden_state

        # Mask padding tokens
        expanded_mask = rationale_attention_mask.unsqueeze(-1).expand(
            token_embeddings.size()
        ).float()

        masked_embeddings = token_embeddings * expanded_mask

        # Mean pooling
        summed_embeddings = masked_embeddings.sum(dim=1)

        token_counts = expanded_mask.sum(dim=1).clamp(min=1e-9)

        rationale_embeddings = summed_embeddings / token_counts

        # Classification
        rationale_embeddings = self.dropout(rationale_embeddings)

        logits = self.classifier(rationale_embeddings)

        return logits
