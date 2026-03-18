import tensorflow as tf
from src.utils.config_loader import load_config

def build_model(input_shape, config=None):
    if config is None:
        config = load_config()

    mc = config["model"]
    tc = config["training"]

    seq_len, n_features = input_shape
    horizon = mc["forecast_horizon"]
    hidden_units = mc["hidden_units"]
    dropout = mc["dropout_rate"]

    inputs = tf.keras.Input(shape=(seq_len, n_features), name="input")
    x = inputs

    for i, units in enumerate(hidden_units):
        return_seq = (i < len(hidden_units) - 1)
        x = tf.keras.layers.LSTM(
            units,
            return_sequences=return_seq,
            dropout=dropout,
            recurrent_dropout=0.1,
            name=f"lstm_{i+1}"
        )(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn_{i+1}")(x)

    x = tf.keras.layers.Dense(32, activation="relu", name="dense_1")(x)
    x = tf.keras.layers.Dropout(dropout, name="dropout_out")(x)
    outputs = tf.keras.layers.Dense(horizon, activation="relu", name="output")(x)

    model = tf.keras.Model(inputs, outputs, name="lstm_forecaster")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=tc["learning_rate"]),
        loss="mse",
        metrics=["mae"]
    )
    return model

if __name__ == "__main__":
    config = load_config()
    seq_len = config["model"]["sequence_length"]
    n_features = 30
    model = build_model((seq_len, n_features), config)
    model.summary()
