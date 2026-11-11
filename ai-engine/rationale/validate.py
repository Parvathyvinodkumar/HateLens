
from pathlib import Path
import re
import pandas as pd

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = BASE_DIR / "dataset" / "processed" / "refined_rationales"
OUTPUT_DIR = BASE_DIR / "dataset" / "processed" / "validated_rationales"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "validation", "test"]

MIN_WORDS = 8
MAX_WORDS = 180

# These phrases are not automatically wrong.
# They are flagged because they can indicate generic reasoning.
GENERIC_PHRASES = [
    "this comment highlights",
    "this statement highlights",
    "it is important to note",
    "the comment can be interpreted",
    "this could potentially",
    "in today's society",
    "overall, this comment",
]

# These terms require careful contextual review.
CLAIM_TERMS = [
    "dehumaniz",
    "threat",
    "violence",
    "slur",
    "stereotyp",
    "discriminat",
    "racist",
    "sexist",
    "homophobic",
    "transphobic",
    "inferior",
    "superior",
]

TRUNCATED_ENDINGS = [
    "if",
    "because",
    "which",
    "that",
    "and",
    "or",
    "but",
    "with",
    "to",
    "the",
    "a",
    "an",
    "of",
    "for",
    "as",
]

# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def normalize(text):
    """Normalize text for approximate quote matching."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def get_quoted_phrases(text):
    """Extract text enclosed in straight or curly quotation marks."""
    patterns = [
        r'"([^"]{2,})"',
        r"'([^']{2,})'",
        r"“([^”]{2,})”",
        r"‘([^’]{2,})’",
    ]

    phrases = []

    for pattern in patterns:
        phrases.extend(re.findall(pattern, str(text)))

    return phrases


def validate_row(row):
    comment = str(row["comment"])
    rationale = str(row["refined_rationale"])

    comment_norm = normalize(comment)
    rationale_norm = normalize(rationale)

    flags = []

    words = rationale.split()
    word_count = len(words)

    # Empty values
    if not comment.strip():
        flags.append("empty_comment")

    if not rationale.strip():
        flags.append("empty_rationale")

    # Length checks
    if word_count < MIN_WORDS:
        flags.append("very_short_rationale")

    if word_count > MAX_WORDS:
        flags.append("very_long_rationale")

    # Possible truncation
    if rationale.strip().endswith(("...", "…")):
        flags.append("possible_truncation")

    last_word = re.sub(
        r"[^a-zA-Z]",
        "",
        words[-1].lower()
    ) if words else ""

    if last_word in TRUNCATED_ENDINGS:
        flags.append("possible_incomplete_sentence")

    # Generic explanation checks
    for phrase in GENERIC_PHRASES:
        if phrase in rationale_norm:
            flags.append("generic_explanation")
            break

    # Potentially strong claims requiring manual review
    for term in CLAIM_TERMS:
        if term in rationale_norm:
            flags.append("strong_claim_requires_review")

            # Only one flag for this category
            break

    # Check quoted evidence against original comment
    quoted_phrases = get_quoted_phrases(rationale)

    for phrase in quoted_phrases:
        phrase_norm = normalize(phrase)

        if phrase_norm and phrase_norm not in comment_norm:
            flags.append("quoted_evidence_not_found")
            break

    # Refinement status
    status = str(row["refinement_status"]).lower().strip()

    if status not in ["refined", "cached"]:
        flags.append("unexpected_refinement_status")

    return {
        "validation_flags": "; ".join(sorted(set(flags))),
        "review_required": len(flags) > 0,
        "rationale_word_count": word_count,
        "quoted_phrase_count": len(quoted_phrases),
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\nHATELENS AI - RATIONALE VALIDATION\n")

    summaries = []

    for split in SPLITS:

        input_path = INPUT_DIR / f"{split}_refined.csv"

        if not input_path.exists():
            print(f"ERROR: Missing file: {input_path}")
            continue

        df = pd.read_csv(input_path)

        required_columns = [
            "comment",
            "original_rationale",
            "refined_rationale",
            "refinement_status",
        ]

        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:
            print(f"ERROR: {split} missing columns: {missing}")
            continue

        print(f"Validating {split}: {len(df)} rows")

        results = df.apply(validate_row, axis=1, result_type="expand")

        validated = pd.concat(
            [df.reset_index(drop=True), results],
            axis=1
        )

        validated["split"] = split

        # Save all rows, including those requiring review
        output_path = OUTPUT_DIR / f"{split}_validation.csv"
        validated.to_csv(output_path, index=False)

        # Save only rows requiring manual review
        flagged = validated[
            validated["review_required"]
        ]

        flagged_path = OUTPUT_DIR / f"{split}_flagged.csv"
        flagged.to_csv(flagged_path, index=False)

        summary = {
            "split": split,
            "total": len(validated),
            "passed_initial_checks": int(
                (~validated["review_required"]).sum()
            ),
            "review_required": int(
                validated["review_required"].sum()
            ),
            "refined": int(
                (validated["refinement_status"] == "refined").sum()
            ),
            "cached": int(
                (validated["refinement_status"] == "cached").sum()
            ),
        }

        summaries.append(summary)

        print("  Passed initial checks:", summary["passed_initial_checks"])
        print("  Requires review:", summary["review_required"])
        print("  Saved:", output_path)

    # Combined summary
    if summaries:

        summary_df = pd.DataFrame(summaries)

        summary_path = OUTPUT_DIR / "validation_summary.csv"
        summary_df.to_csv(summary_path, index=False)

        print("\nVALIDATION SUMMARY")
        print(summary_df.to_string(index=False))

        print("\nValidation completed.")
        print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
