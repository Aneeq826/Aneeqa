"""Model factory functions for the toxic comment classifier."""

import tensorflow as tf

from src import config

_AUC = lambda: tf.keras.metrics.AUC(name="auc", multi_label=True)
_COMPILE = dict(loss="binary_crossentropy", optimizer="adam")


def build_lstm_model() -> tf.keras.Model:
    """Single-layer LSTM with global max pooling."""
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(input_dim=config.MAX_FEATURES, output_dim=config.EMBEDDING_DIM, input_shape=(config.MAX_LEN,)),
        tf.keras.layers.LSTM(60, return_sequences=True),
        tf.keras.layers.GlobalMaxPooling1D(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(50, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(len(config.LABEL_COLS), activation="sigmoid"),
    ])
    model.compile(**_COMPILE, metrics=[_AUC()])
    return model


def build_bilstm_model() -> tf.keras.Model:
    """Bidirectional LSTM with global max pooling."""
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(input_dim=config.MAX_FEATURES, output_dim=config.EMBEDDING_DIM, input_shape=(config.MAX_LEN,)),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(60, return_sequences=True)),
        tf.keras.layers.GlobalMaxPooling1D(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(50, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(len(config.LABEL_COLS), activation="sigmoid"),
    ])
    model.compile(**_COMPILE, metrics=[_AUC()])
    return model


def build_conv_lstm_model() -> tf.keras.Model:
    """Conv1D feature extractor followed by a Bidirectional LSTM."""
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(input_dim=config.MAX_FEATURES, output_dim=config.EMBEDDING_DIM, input_shape=(config.MAX_LEN,)),
        tf.keras.layers.Conv1D(64, kernel_size=5, activation="relu"),
        tf.keras.layers.MaxPooling1D(pool_size=4),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(60, return_sequences=True)),
        tf.keras.layers.GlobalMaxPooling1D(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(50, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(len(config.LABEL_COLS), activation="sigmoid"),
    ])
    model.compile(**_COMPILE, metrics=[_AUC()])
    return model


MODELS = {
    "lstm": build_lstm_model,
    "bilstm": build_bilstm_model,
    "conv_lstm": build_conv_lstm_model,
}
