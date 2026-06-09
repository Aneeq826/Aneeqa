"""Data loading, tokenization, and sequence padding for the toxic comment classifier."""

import pickle

import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from src import config


def load_train_data() -> tuple[pd.Series, pd.DataFrame]:
    df = pd.read_csv(config.TRAIN_CSV)
    df["comment_text"] = df["comment_text"].fillna("")
    return df["comment_text"], df[config.LABEL_COLS]


def load_test_data() -> tuple[pd.Series, pd.DataFrame]:
    test = pd.read_csv(config.TEST_CSV)
    labels = pd.read_csv(config.TEST_LABELS_CSV)
    df = test.merge(labels, on="id")
    df = df[(df[config.LABEL_COLS] != -1).all(axis=1)]
    return df["comment_text"], df[config.LABEL_COLS]


def fit_and_save_tokenizer(X_texts: pd.Series) -> Tokenizer:
    tokenizer = Tokenizer(num_words=config.MAX_FEATURES)
    tokenizer.fit_on_texts(X_texts)
    with open(config.TOKENIZER_PATH, "wb") as f:
        pickle.dump(tokenizer, f)
    return tokenizer


def load_tokenizer() -> Tokenizer:
    if not config.TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            f"Tokenizer not found at {config.TOKENIZER_PATH}. Run train.py first."
        )
    with open(config.TOKENIZER_PATH, "rb") as f:
        return pickle.load(f)


def texts_to_padded(texts: pd.Series, tokenizer: Tokenizer) -> np.ndarray:
    sequences = tokenizer.texts_to_sequences(texts)
    return pad_sequences(sequences, maxlen=config.MAX_LEN)
