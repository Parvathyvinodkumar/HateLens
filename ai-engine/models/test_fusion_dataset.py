
from transformers import AutoTokenizer

from fusion_dataset import load_fusion_dataset


COMMENT_MODEL = "distilbert-base-uncased"
RATIONALE_MODEL = "roberta-base"


def main():

    print("Loading tokenizers...")

    comment_tokenizer = AutoTokenizer.from_pretrained(
        COMMENT_MODEL
    )

    rationale_tokenizer = AutoTokenizer.from_pretrained(
        RATIONALE_MODEL
    )

    print("\nLoading and validating datasets...")

    splits = {}

    for split in ["train", "validation", "test"]:

        dataset = load_fusion_dataset(
            split=split,
            comment_tokenizer=comment_tokenizer,
            rationale_tokenizer=rationale_tokenizer
        )

        splits[split] = dataset

    print("\n--- DATASET VERIFICATION ---")

    expected_sizes = {
        "train": 748,
        "validation": 125,
        "test": 125
    }

    all_passed = True

    for split, expected_size in expected_sizes.items():

        actual_size = len(splits[split])

        passed = actual_size == expected_size

        print(
            f"{split}: {actual_size}/{expected_size} "
            f"{'PASSED' if passed else 'FAILED'}"
        )

        if not passed:
            all_passed = False

    # Inspect one training sample
    sample = splits["train"][0]

    print("\n--- SAMPLE TENSOR SHAPES ---")

    for key, value in sample.items():
        print(f"{key}: {value.shape}")

    # Check labels
    print("\n--- LABEL CHECK ---")

    for split, dataset in splits.items():

        unique_labels = dataset.labels.unique().tolist()

        print(f"{split} labels: {unique_labels}")

        if not set(unique_labels).issubset({0, 1}):
            all_passed = False

    # Check tokenized tensors
    tensor_keys = [
        "comment_input_ids",
        "comment_attention_mask",
        "rationale_input_ids",
        "rationale_attention_mask"
    ]

    for key in tensor_keys:

        if not torch_check(
            all(
                key in splits["train"][i]
                for i in range(len(splits["train"]))
            )
        ):
            all_passed = False

    print("\n--- FINAL RESULT ---")

    if all_passed:
        print("ALL DATASET TESTS PASSED.")
    else:
        print("DATASET TESTS FAILED. Review the errors above.")


def torch_check(condition):
    return condition


if __name__ == "__main__":
    main()
