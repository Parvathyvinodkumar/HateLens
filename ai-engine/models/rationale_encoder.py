
import torch
import torch.nn as nn
from transformers import AutoModel


class RationaleEncoder(nn.Module):
    """
    RoBERTa-based encoder for refined text rationales.

    Input:
        input_ids: Token IDs [batch_size, sequence_length]
        attention_mask: Attention mask [batch_size, sequence_length]

    Output:
        Rationale embeddings [batch_size, hidden_size]
    """

    def __init__(
        self,
        model_name="roberta-base",
        freeze_encoder=False
    ):
        super().__init__()

        self.model_name = model_name

        # Load pretrained RoBERTa
        self.roberta = AutoModel.from_pretrained(model_name)

        self.hidden_size = self.roberta.config.hidden_size

        # Optional freezing for controlled experiments
        if freeze_encoder:
            for parameter in self.roberta.parameters():
                parameter.requires_grad = False

    def forward(self, input_ids, attention_mask):

        # Obtain contextual token representations
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Shape: [batch_size, sequence_length, hidden_size]
        token_embeddings = outputs.last_hidden_state

        # Expand attention mask to match embedding dimensions
        expanded_mask = attention_mask.unsqueeze(-1).expand(
            token_embeddings.size()
        ).float()

        # Ignore padding tokens during pooling
        masked_embeddings = token_embeddings * expanded_mask

        # Sum valid token embeddings
        summed_embeddings = masked_embeddings.sum(dim=1)

        # Count valid tokens
        token_counts = expanded_mask.sum(dim=1).clamp(min=1e-9)

        # Masked mean pooling
        rationale_embeddings = summed_embeddings / token_counts

        return rationale_embeddings
