
import torch
from comment_only_model import CommentOnlyModel


def main():

    model = CommentOnlyModel(
        model_name="distilbert-base-uncased",
        num_classes=2,
        freeze_encoder=True
    )

    model.eval()

    batch_size = 2
    sequence_length = 128

    comment_input_ids = torch.randint(
        0,
        1000,
        (batch_size, sequence_length)
    )

    comment_attention_mask = torch.ones(
        batch_size,
        sequence_length,
        dtype=torch.long
    )

    with torch.no_grad():

        logits = model(
            comment_input_ids=comment_input_ids,
            comment_attention_mask=comment_attention_mask
        )

    print("Logits shape:", logits.shape)

    print(
        "Expected shape:",
        torch.Size([2, 2])
    )

    print(
        "All values finite:",
        torch.isfinite(logits).all().item()
    )

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("Total parameters:", total_parameters)

    print(
        "Trainable parameters:",
        trainable_parameters
    )

    assert logits.shape == (2, 2)

    assert torch.isfinite(logits).all()

    assert not any(
        parameter.requires_grad
        for parameter in model.distilbert.parameters()
    )

    print("\nComment-only model test PASSED.")


if __name__ == "__main__":
    main()
