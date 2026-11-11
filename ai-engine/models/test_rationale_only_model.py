
import torch
from rationale_only_model import RationaleOnlyModel


def main():

    model = RationaleOnlyModel(
        model_name="roberta-base",
        num_classes=2,
        freeze_encoder=True
    )

    model.eval()

    batch_size = 2
    sequence_length = 160

    rationale_input_ids = torch.randint(
        0, 1000, (batch_size, sequence_length)
    )

    rationale_attention_mask = torch.ones(
        batch_size, sequence_length, dtype=torch.long
    )

    with torch.no_grad():
        logits = model(
            rationale_input_ids=rationale_input_ids,
            rationale_attention_mask=rationale_attention_mask
        )

    print("Logits shape:", logits.shape)
    print("Expected shape:", torch.Size([2, 2]))
    print("All values finite:", torch.isfinite(logits).all().item())

    trainable_parameters = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Total parameters:", total_parameters)
    print("Trainable parameters:", trainable_parameters)

    assert logits.shape == (2, 2)
    assert torch.isfinite(logits).all()

    print("\nRationale-only model test PASSED.")


if __name__ == "__main__":
    main()
