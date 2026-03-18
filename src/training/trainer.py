import numpy as np
import json
from pathlib import Path
from datetime import datetime
import tensorflow as tf
from src.utils.config_loader import load_config
from src.models.lstm_model import build_model

def run():
    config = load_config()
    tc = config["training"]
    mc = config["model"]

    tf.random.set_seed(tc["seed"])
    np.random.seed(tc["seed"])

    features_dir = Path(config["paths"]["features_data"])
    models_dir = Path(config["paths"]["models"])
    artifacts_dir = Path(config["paths"]["artifacts"])
    models_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    print("Loading datasets...")
    X_train = np.load(features_dir / "X_train.npy")
    y_train = np.load(features_dir / "y_train.npy")
    X_val = np.load(features_dir / "X_val.npy")
    y_val = np.load(features_dir / "y_val.npy")
    print(f"X_train: {X_train.shape}, X_val: {X_val.shape}")

    input_shape = (X_train.shape[1], X_train.shape[2])
    model = build_model(input_shape, config)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=tc["learning_rate"]),
        loss="mse",
        metrics=["mae"]
    )

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_path = models_dir / f"model_{run_id}.keras"
    print(f"\nRun ID: {run_id}")

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
    ]

    print("\nStarting training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=tc["epochs"],
        batch_size=tc["batch_size"],
        callbacks=callbacks,
        verbose=1
    )

    best_val_loss = min(history.history["val_loss"])
    best_val_mae = min(history.history["val_mae"])
    epochs_trained = len(history.history["loss"])

    print(f"\nTraining complete.")
    print(f"Epochs trained: {epochs_trained}")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Best val MAE: {best_val_mae:.4f}")

    experiment = {
        "run_id": run_id,
        "epochs_trained": epochs_trained,
        "best_val_loss": float(best_val_loss),
        "best_val_mae": float(best_val_mae),
        "model_path": str(checkpoint_path),
        "config": {
            "hidden_units": mc["hidden_units"],
            "dropout": mc["dropout_rate"],
            "batch_size": tc["batch_size"],
            "learning_rate": tc["learning_rate"],
            "sequence_length": mc["sequence_length"],
            "forecast_horizon": mc["forecast_horizon"]
        },
        "history": {
            "loss": history.history["loss"],
            "val_loss": history.history["val_loss"],
            "val_mae": history.history["val_mae"]
        }
    }

    exp_path = artifacts_dir / f"experiment_{run_id}.json"
    with open(exp_path, "w") as f:
        json.dump(experiment, f, indent=2)
    print(f"Experiment saved -> {exp_path}")
    return model, history, run_id

if __name__ == "__main__":
    run()
