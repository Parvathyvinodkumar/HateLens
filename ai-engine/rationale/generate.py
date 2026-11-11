
import hashlib
import json
import time
import requests
import pandas as pd

from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_NAME = "mistral:7b"

OLLAMA_URL = "http://localhost:11434/api/generate"

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "dataset" / "processed"

OUTPUT_DIR = DATA_DIR / "rationales"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CACHE_FILE = OUTPUT_DIR / "rationale_cache.json"

INPUT_FILES = {
    "train": DATA_DIR / "train.csv",
    "validation": DATA_DIR / "validation.csv",
    "test": DATA_DIR / "test.csv"
}

OUTPUT_FILES = {
    split: OUTPUT_DIR / f"{split}_rationales.csv"
    for split in INPUT_FILES
}

# Process comments in small chunks.
BATCH_SIZE = 8

# Retry failed Ollama requests.
MAX_RETRIES = 3

# Maximum time to wait for one generation.
REQUEST_TIMEOUT = 300

# None means process the entire dataset.
# Set to 2 temporarily to test only two comments per split.
MAX_SAMPLES_PER_SPLIT = None

PROMPT_VERSION = "v1"


# ==========================================
# 2. LOAD CACHE
# ==========================================

def load_cache():

    if not CACHE_FILE.exists():
        return {}

    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):

        print("Warning: Cache could not be loaded.")
        print("Starting with an empty cache.")

        return {}


def save_cache(cache):

    temporary_file = CACHE_FILE.with_suffix(".tmp")

    with open(temporary_file, "w", encoding="utf-8") as file:

        json.dump(
            cache,
            file,
            indent=2,
            ensure_ascii=False
        )

    temporary_file.replace(CACHE_FILE)


# ==========================================
# 3. GENERATE UNIQUE CACHE KEY
# ==========================================

def get_cache_key(comment):

    content = (
        MODEL_NAME
        + PROMPT_VERSION
        + comment
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


# ==========================================
# 4. CREATE RATIONALE PROMPT
# ==========================================

def create_prompt(comment):

    prompt = f"""
You are a linguistic analysis assistant helping researchers
study potentially harmful language in online comments.

Analyze the following social media comment.

COMMENT:
{comment}

TASK:

Explain the specific words, phrases, tone, or linguistic
features that are relevant when assessing potentially
hateful or discriminatory language.

Instructions:

1. Base your explanation only on the supplied comment.
2. Identify specific words or phrases when relevant.
3. Explain whether the language targets a person or group.
4. Consider whether the wording expresses hostility,
   stereotyping, dehumanization, or discrimination.
5. If there is no clear evidence of harmful language,
   explicitly mention that.
6. Do not invent context or assume the author's identity.
7. Do not introduce facts that are absent from the comment.
8. Do not simply repeat the comment.
9. Keep the explanation concise, approximately 2 to 4 sentences.
10. Do not output a hate/non-hate class label.
11. Do not output a numerical score.
12. Do not use markdown headings or bullet points.

Return only the linguistic explanation.
"""

    return prompt


# ==========================================
# 5. CHECK OLLAMA CONNECTION
# ==========================================

def check_ollama():

    try:

        response = requests.get(
            "http://127.0.0.1:11434/api/tags",
            timeout=10
        )

        response.raise_for_status()

        models = response.json().get("models", [])

        available_models = [
            model["name"] for model in models
        ]

        print("\nAvailable Ollama models:")
        print(available_models)

        if not any(
            name == MODEL_NAME
            or name.startswith(MODEL_NAME + ":")
            for name in available_models
        ):

            raise RuntimeError(
                f"{MODEL_NAME} is not available in Ollama."
            )

        print("Ollama connection successful.")

    except requests.RequestException as error:

        raise RuntimeError(
            "Cannot connect to Ollama. "
            "Make sure Ollama is running."
        ) from error


# ==========================================
# 6. GENERATE ONE RATIONALE
# ==========================================

def generate_rationale(comment):

    prompt = create_prompt(comment)

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0.1,
            "top_p": 0.9,
            "num_predict": 180
        }
    }

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            response = requests.post(
                OLLAMA_URL,
                json=payload,
                timeout=REQUEST_TIMEOUT
            )

            response.raise_for_status()

            result = response.json()

            rationale = result.get(
                "response", ""
            ).strip()

            if not rationale:

                raise ValueError(
                    "Ollama returned an empty rationale."
                )

            return rationale

        except (
            requests.RequestException,
            ValueError
        ) as error:

            print(
                f"\nGeneration failed "
                f"(attempt {attempt}/{MAX_RETRIES}): {error}"
            )

            if attempt < MAX_RETRIES:

                time.sleep(3 * attempt)

    return None


# ==========================================
# 7. LOAD INPUT WITHOUT LABELS
# ==========================================

def load_comments(file_path):

    dataframe = pd.read_csv(file_path)

    if "comment" not in dataframe.columns:

        raise ValueError(
            f"'comment' column missing in {file_path}"
        )

    # Deliberately select ONLY the comment column.
    comments = dataframe[["comment"]].copy()

    comments["comment"] = (
        comments["comment"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    comments = comments[
        comments["comment"] != ""
    ].reset_index(drop=True)

    if MAX_SAMPLES_PER_SPLIT is not None:

        comments = comments.head(
            MAX_SAMPLES_PER_SPLIT
        )

    return comments


# ==========================================
# 8. PROCESS ONE DATASET SPLIT
# ==========================================

def process_split(split_name, cache):

    input_file = INPUT_FILES[split_name]

    output_file = OUTPUT_FILES[split_name]

    print("\n" + "=" * 55)
    print(f"PROCESSING: {split_name.upper()}")
    print("=" * 55)

    comments_df = load_comments(input_file)

    total = len(comments_df)

    print("Total comments:", total)

    results = []

    generated_count = 0
    cached_count = 0
    failed_count = 0

    # Process in batches to make progress easier to track.
    for batch_start in range(0, total, BATCH_SIZE):

        batch_end = min(
            batch_start + BATCH_SIZE,
            total
        )

        batch = comments_df.iloc[
            batch_start:batch_end
        ]

        print(
            f"\nBatch {batch_start // BATCH_SIZE + 1}: "
            f"comments {batch_start + 1}-{batch_end}"
        )

        for index, row in batch.iterrows():

            comment = row["comment"]

            cache_key = get_cache_key(comment)

            rationale = None

            status = None

            # Check cache first.
            if cache_key in cache:

                cached_rationale = cache[cache_key].get(
                    "rationale"
                )

                if cached_rationale:

                    rationale = cached_rationale

                    status = "cached"

                    cached_count += 1

            # Generate only if not cached.
            if rationale is None:

                print(
                    f"Generating rationale "
                    f"{index + 1}/{total}..."
                )

                rationale = generate_rationale(
                    comment
                )

                if rationale:

                    status = "generated"

                    cache[cache_key] = {
                        "rationale": rationale,
                        "model": MODEL_NAME,
                        "prompt_version": PROMPT_VERSION
                    }

                    generated_count += 1

                    # Save immediately to support recovery.
                    save_cache(cache)

                else:

                    status = "failed"

                    failed_count += 1

            results.append({

                "comment": comment,

                "rationale": rationale or "",

                "generation_status": status

            })

        # Save progress after each batch.
        results_df = pd.DataFrame(results)

        results_df.to_csv(
            output_file,
            index=False,
            encoding="utf-8"
        )

        print(
            f"Batch completed. "
            f"Saved {len(results)} records."
        )

    print("\nSplit summary:")
    print("Generated:", generated_count)
    print("Loaded from cache:", cached_count)
    print("Failed:", failed_count)

    print("Output:", output_file)

    return {
        "split": split_name,
        "total": total,
        "generated": generated_count,
        "cached": cached_count,
        "failed": failed_count
    }


# ==========================================
# 9. MAIN FUNCTION
# ==========================================

def main():

    print("\nHATELENS AI - RATIONALE GENERATION")

    print("Model:", MODEL_NAME)

    check_ollama()

    cache = load_cache()

    print(
        "\nExisting cached rationales:",
        len(cache)
    )

    summaries = []

    for split_name in INPUT_FILES:

        summary = process_split(
            split_name,
            cache
        )

        summaries.append(summary)

    print("\n" + "=" * 55)
    print("RATIONALE GENERATION SUMMARY")
    print("=" * 55)

    summary_df = pd.DataFrame(summaries)

    print(summary_df.to_string(index=False))

    summary_df.to_csv(
        OUTPUT_DIR / "generation_summary.csv",
        index=False
    )

    total_failed = sum(
        item["failed"] for item in summaries
    )

    print("\nAll splits processed.")

    print("Total failed generations:", total_failed)

    print("Results saved in:", OUTPUT_DIR)

    if total_failed:

        print(
            "\nSome comments failed. "
            "Run the script again to retry them."
        )

    else:

        print("\nALL RATIONALES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":

    main()
