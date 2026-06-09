"""Single-comment classification for the toxic comment classifier.

Run with:
    python -m src.predict "your comment text here"
    echo "your comment" | python -m src.predict
"""

import argparse
import sys

import tensorflow as tf

from src import config, data

TOXIC_THRESHOLD = 0.5
CATEGORY_THRESHOLD = 0.3


def classify_comment(text: str, model=None, tokenizer=None) -> dict:
    """Classify a single comment for toxicity.

    Returns a dict with:
        verdict    : "BAD" if any label exceeds TOXIC_THRESHOLD, else "GOOD"
        scores     : {label: float} for all 6 labels
        triggered  : list of labels with score > CATEGORY_THRESHOLD, sorted by score desc
        max_score  : float, highest score across all labels
    """
    if model is None:
        model = tf.keras.models.load_model(config.MODEL_PATH)
    if tokenizer is None:
        tokenizer = data.load_tokenizer()

    X_padded = data.texts_to_padded([text], tokenizer)
    scores_arr = model.predict(X_padded, verbose=0)[0]

    scores = {label: float(score) for label, score in zip(config.LABEL_COLS, scores_arr)}
    max_score = max(scores.values())
    verdict = "BAD" if max_score > TOXIC_THRESHOLD else "GOOD"
    triggered = sorted(
        [label for label, score in scores.items() if score > CATEGORY_THRESHOLD],
        key=lambda l: scores[l],
        reverse=True,
    )

    return {"verdict": verdict, "scores": scores, "triggered": triggered, "max_score": max_score}


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify a comment for toxicity.")
    parser.add_argument("text", nargs="*", help="Comment text. Reads from stdin if omitted.")
    args = parser.parse_args()

    if args.text:
        text = " ".join(args.text)
    else:
        text = sys.stdin.read().strip()

    if not text:
        parser.error("No comment text provided.")

    result = classify_comment(text)

    display_text = text[:100] + "..." if len(text) > 100 else text
    scores_sorted = sorted(result["scores"].items(), key=lambda x: x[1], reverse=True)

    print()
    print(f"  Comment : {display_text}")
    print(f"  Verdict : {result['verdict']}")
    print()
    print("  Scores (descending):")
    for label, score in scores_sorted:
        print(f"    {label:20s}  {score:.4f}")
    print()
    print(f"  Triggered categories (> {CATEGORY_THRESHOLD}):")
    if result["triggered"]:
        for label in result["triggered"]:
            print(f"    {label:20s}  {result['scores'][label]:.4f}")
    else:
        print("    none")
    print()


if __name__ == "__main__":
    main()
