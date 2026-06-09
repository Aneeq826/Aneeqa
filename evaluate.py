"""Evaluation script for the toxic comment classifier. Run with: python -m src.evaluate"""

import numpy as np
import tensorflow as tf
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from src import config, data


def main() -> None:
    print("Loading model...")
    model = tf.keras.models.load_model(config.MODEL_PATH)

    print("Loading tokenizer...")
    tokenizer = data.load_tokenizer()

    print("Loading test data...")
    X_texts, Y_true = data.load_test_data()
    print(f"Test samples: {len(X_texts)}")

    print("Padding sequences...")
    X_padded = data.texts_to_padded(X_texts, tokenizer)

    print("Generating predictions...")
    Y_pred = model.predict(X_padded, batch_size=config.BATCH_SIZE, verbose=1)

    print("\n" + "=" * 50)
    print("Per-label ROC-AUC")
    print("=" * 50)
    valid_aucs = []
    for i, label in enumerate(config.LABEL_COLS):
        try:
            auc = roc_auc_score(Y_true.iloc[:, i], Y_pred[:, i])
            valid_aucs.append(auc)
            print(f"  {label:20s}  {auc:.4f}")
        except ValueError:
            print(f"  {label:20s}  N/A (single class)")

    mean_auc = float(np.mean(valid_aucs)) if valid_aucs else float("nan")
    print(f"\n  {'Mean ROC-AUC':20s}  {mean_auc:.4f}")

    print("\n" + "=" * 50)
    print("Threshold = 0.5  |  Precision / Recall / F1")
    print("=" * 50)
    Y_binary = (Y_pred > 0.5).astype(int)
    print(f"  {'Label':20s}  {'Precision':>10}  {'Recall':>10}  {'F1':>10}")
    print(f"  {'-'*20}  {'-'*10}  {'-'*10}  {'-'*10}")
    for i, label in enumerate(config.LABEL_COLS):
        p, r, f, _ = precision_recall_fscore_support(
            Y_true.iloc[:, i],
            Y_binary[:, i],
            average="binary",
            pos_label=1,
            zero_division=0,
        )
        print(f"  {label:20s}  {p:>10.4f}  {r:>10.4f}  {f:>10.4f}")

    print("\n" + "=" * 50)
    print("Summary")
    print("=" * 50)
    print(f"  Mean ROC-AUC   : {mean_auc:.4f}")
    print(f"  Model          : {config.MODEL_PATH}")
    print(f"  Test samples   : {len(X_texts)}")
    print("=" * 50)


if __name__ == "__main__":
    main()
