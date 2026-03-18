import numpy as np
import pandas as pd
import tensorflow as tf
import json
from pathlib import Path
from src.utils.config_loader import load_config

def weighted_mse(y_true, y_pred):
    weights = 1.0 + y_true * 2.0
    return tf.reduce_mean(weights * tf.square(y_true - y_pred))

def get_latest_model(models_dir):
    models = sorted(Path(models_dir).glob("*.keras"))
    if not models:
        raise FileNotFoundError(f"No model found in {models_dir}")
    latest = models[-1]
    print(f"Loading model: {latest.name}")
    return tf.keras.models.load_model(
        str(latest),
        custom_objects={"weighted_mse": weighted_mse}
    )

def run():
    config = load_config()
    features_dir = Path(config["paths"]["features_data"])
    models_dir = Path(config["paths"]["models"])
    predictions_dir = Path(config["paths"]["predictions"])
    predictions_dir.mkdir(parents=True, exist_ok=True)

    model = get_latest_model(models_dir)

    print("Loading val data for inference...")
    X_val = np.load(features_dir / "X_val.npy")
    y_val = np.load(features_dir / "y_val.npy")
    print(f"X_val shape: {X_val.shape}")

    print("Running batch predictions...")
    y_pred = model.predict(X_val, batch_size=1024, verbose=1)

    mae = np.mean(np.abs(y_pred - y_val))
    rmse = np.sqrt(np.mean((y_pred - y_val) ** 2))
    print(f"\nTest MAE:  {mae:.4f}")
    print(f"Test RMSE: {rmse:.4f}")

    results = pd.DataFrame({
        "sequence_id": range(len(y_pred)),
        "mae": np.mean(np.abs(y_pred - y_val), axis=1),
        "rmse": np.sqrt(np.mean((y_pred - y_val) ** 2, axis=1))
    })

    for day in [0, 6, 13, 27]:
        results[f"pred_day_{day+1}"] = y_pred[:, day]
        results[f"actual_day_{day+1}"] = y_val[:, day]

    output_path = predictions_dir / "predictions.csv"
    results.to_csv(output_path, index=False)
    print(f"\nSaved predictions -> {output_path}")
    print(results.head(10).to_string())
    return results

if __name__ == "__main__":
    run()
