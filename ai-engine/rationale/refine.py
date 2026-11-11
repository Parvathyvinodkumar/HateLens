
import hashlib
import json
import time
import requests
import pandas as pd

from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_NAME = "mistral:7b"

OLLAMA_URL = "http://localhost:11434/api/generate"

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = BASE_DIR / "dataset" / "processed" / "rationales"

OUTPUT_DIR = (
    BASE_DIR / "dataset" / "processed" / "refined_rationales"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CACHE_FILE = OUTPUT_DIR / "refinement_cache.json"

SPLITS = ["train", "validation", "test"]

MAX_RETRIES = 3
REQUEST_TIMEOUT = 300

# Test on a small sample first.
MAX_SAMPLES_PER_SPLIT = None

PROMPT_VERSION = "refinement_v1"


# ==========================================
# CACHE
# ==========================================

def load_cache():

    if not CACHE_FILE.exists():
        return {}

    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        print("Warning: Could not load refinement cache.")
        return {}


def save_cache(cache):

    temp_file = CACHE_FILE.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(cache, file, indent=2, ensure_ascii=False)

    temp_file.replace(CACHE_FILE)


def cache_key(comment, rationale):

    content = (
        MODEL_NAME
        + PROMPT_VERSION
        + comment
        + rationale
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


# ==========================================
# REFINEMENT PROMPT
# ==========================================

def create_prompt(comment, old_rationale):

    return f"""
You are reviewing a machine-generated linguistic explanation
for a research dataset about potentially hateful language.

ORIGINAL COMMENT:
{comment}

EXISTING EXPLANATION:
{old_rationale}

Your task is to correct and rewrite the explanation.

STRICT RULES:

1. Use only evidence directly supported by the original comment.
2. Do not invent the author's intention, identity, target, or context.
3. Do not infer discrimination merely because a demographic,
   cultural, religious, or other identity group is mentioned.
4. Do not call a word a slur unless it is clearly being used
   as a slur in this comment.
5. Profanity alone does not establish hate speech.
6. Distinguish criticism, disagreement, insults, stereotypes,
   threats, and group-directed hostility.
7. Do not describe language as dehumanizing unless the wording
   actually compares people to animals, objects, or otherwise
   denies their humanity.
8. If the comment is ambiguous, explicitly state that the
   available wording does not establish a clear interpretation.
9. Do not add facts or assumptions absent from the comment.
10. Identify short, exact phrases from the original comment
    when they provide relevant evidence.
11. Do not force a hate or non-hate conclusion.
12. Do not output a class label or numerical score.
13. Write 2 to 4 concise sentences.
14. Do not repeat generic filler statements.

Return only the corrected explanation.
"""


# ==========================================
# OLLAMA REFINEMENT
# ==========================================

def refine_rationale(comment, old_rationale):

    payload = {
        "model": MODEL_NAME,
        "prompt": create_prompt(comment, old_rationale),
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0.0,
            "top_p": 0.8,
            "num_predict": 240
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

            refined = result.get("response", "").strip()

            if not refined:
                raise ValueError("Empty refinement response.")

            return refined

        except (
            requests.RequestException,
            ValueError
        ) as error:

            print(
                f"Refinement error "
                f"({attempt}/{MAX_RETRIES}): {error}"
            )

            if attempt < MAX_RETRIES:
                time.sleep(3 * attempt)

    return None


# ==========================================
# PROCESS ONE SPLIT
# ==========================================

def process_split(split, cache):

    input_file = INPUT_DIR / f"{split}_rationales.csv"

    output_file = OUTPUT_DIR / f"{split}_refined.csv"

    if not input_file.exists():
        raise FileNotFoundError(input_file)

    df = pd.read_csv(input_file)

    required = {"comment", "rationale"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"Missing required columns in {input_file}"
        )

    if MAX_SAMPLES_PER_SPLIT is not None:
        df = df.head(MAX_SAMPLES_PER_SPLIT).copy()

    results = []

    generated = 0
    cached = 0
    failed = 0

    print(f"\nRefining {split}: {len(df)} comments")

    for index, row in df.iterrows():

        comment = str(row["comment"]).strip()

        old_rationale = str(row["rationale"]).strip()

        if not comment or not old_rationale:
            refined = ""
            status = "failed"
            failed += 1

        else:

            key = cache_key(comment, old_rationale)

            if key in cache:

                refined = cache[key].get("refined", "")

                if refined:
                    status = "cached"
                    cached += 1
                else:
                    refined = None

            else:
                refined = None

            if refined is None:

                print(
                    f"{split}: refining "
                    f"{index + 1}/{len(df)}"
                )

                refined = refine_rationale(
                    comment,
                    old_rationale
                )

                if refined:

                    status = "refined"

                    cache[key] = {
                        "refined": refined,
                        "model": MODEL_NAME,
                        "prompt_version": PROMPT_VERSION
                    }

                    save_cache(cache)

                    generated += 1

                else:

                    status = "failed"
                    refined = ""
                    failed += 1

        results.append({
            "comment": comment,
            "original_rationale": old_rationale,
            "refined_rationale": refined,
            "refinement_status": status
        })

        # Save progress after every row.
        pd.DataFrame(results).to_csv(
            output_file,
            index=False,
            encoding="utf-8"
        )

    print("\nSplit results:")
    print("Refined:", generated)
    print("Cached:", cached)
    print("Failed:", failed)
    print("Saved:", output_file)

    return {
        "split": split,
        "total": len(df),
        "refined": generated,
        "cached": cached,
        "failed": failed
    }


# ==========================================
# MAIN
# ==========================================

def main():

    print("\nHATELENS AI - RATIONALE REFINEMENT")

    try:

        response = requests.get(
            "http://localhost:11434/api/tags",
            timeout=10
        )

        response.raise_for_status()

    except requests.RequestException as error:

        raise RuntimeError(
            "Ollama is not running."
        ) from error

    cache = load_cache()

    summaries = []

    for split in SPLITS:

        summary = process_split(split, cache)

        summaries.append(summary)

    summary_df = pd.DataFrame(summaries)

    summary_df.to_csv(
        OUTPUT_DIR / "refinement_summary.csv",
        index=False
    )

    print("\nREFINEMENT SUMMARY")

    print(summary_df.to_string(index=False))

    print("\nRefinement completed.")


if __name__ == "__main__":
    main()
