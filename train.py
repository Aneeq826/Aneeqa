"""Training script for the toxic comment classifier. Run with: python -m src.train --model conv_lstm"""

import argparse
import random

import numpy as np
import tensorflow as tf

from src import config, data, model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a toxic comment classifier.")
    parser.add_argument("--model", choices=["lstm", "bilstm", "conv_lstm"], default="conv_lstm")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    args = parser.parse_args()

    random.seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    tf.random.set_seed(config.RANDOM_SEED)

    print("Loading training data...")
    X_texts, Y = data.load_train_data()

    print("Fitting tokenizer...")
    tokenizer = data.fit_and_save_tokenizer(X_texts)

    print("Padding sequences...")
    X_padded = data.texts_to_padded(X_texts, tokenizer)

    print(f"Building model: {args.model}")
    model_fn = model.MODELS[args.model]
    model_instance = model_fn()
    model_instance.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=2, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(config.MODEL_PATH),
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
    ]

    model_instance.fit(
        X_padded,
        Y,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=config.VALIDATION_SPLIT,
        callbacks=callbacks,
        verbose=1,
    )

    print(f"Training complete. Best model saved to {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
