import numpy as np
import pandas as pd
from pathlib import Path
from src.utils.config_loader import load_config

FEATURE_COLS = [
    "sales_lag_7", "sales_lag_14", "sales_lag_28", "sales_lag_56", "sales_lag_364",
    "sales_roll_mean_7", "sales_roll_std_7",
    "sales_roll_mean_28", "sales_roll_std_28",
    "sales_trend_28", "yoy_ratio",
    "dow_sin", "dow_cos", "month_sin", "month_cos",
    "day_of_month", "is_weekend", "has_event",
    "snap_CA", "snap_TX", "snap_WI",
    "sell_price", "price_lag_1w", "price_pct_change", "price_vs_mean",
    "item_id_enc", "dept_id_enc", "cat_id_enc", "store_id_enc", "state_id_enc"
]

def build_sequences(df, seq_len=28, horizon=28):
    print(f"Building sequences (input={seq_len}d, forecast={horizon}d)...")
    X, y, ids, scales = [], [], [], []

    for item_id, group in df.groupby("id"):
        group = group.sort_values("date").reset_index(drop=True)

        scale = group["sales"].replace(0, np.nan).mean()
        if np.isnan(scale) or scale < 0.01:
            scale = 1.0

        features = group[FEATURE_COLS].copy()
        for col in features.columns:
            if col.startswith("sales_"):
                features[col] = features[col] / scale

        features = features.fillna(0).values.astype(np.float32)
        targets = (group["sales"].values / scale).astype(np.float32)

        n = len(group)
        for i in range(seq_len, n - horizon + 1):
            X.append(features[i - seq_len:i])
            y.append(targets[i:i + horizon])
            ids.append(item_id)
            scales.append(scale)

    print(f"Total sequences: {len(X)}")
    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.float32),
        ids,
        np.array(scales, dtype=np.float32)
    )

def run():
    config = load_config()
    features_dir = Path(config["paths"]["features_data"])
    seq_len = config["model"]["sequence_length"]
    horizon = config["model"]["forecast_horizon"]

    print("Loading features...")
    df = pd.read_parquet(features_dir / "features.parquet")
    print(f"Loaded: {df.shape}")

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"].isin(["train", "val"])]

    print("\n--- Train set ---")
    X_train, y_train, _, scales_train = build_sequences(train_df, seq_len, horizon)

    print("\n--- Val set ---")
    X_val, y_val, _, scales_val = build_sequences(val_df, seq_len, horizon)

    print(f"\nX_train: {X_train.shape}  y_train: {y_train.shape}")
    print(f"X_val:   {X_val.shape}  y_val:   {y_val.shape}")
    print(f"y_train range: {y_train.min():.3f} - {y_train.max():.3f}")
    print(f"y_train mean:  {y_train.mean():.3f}")
    print(f"Features per timestep: {X_train.shape[2]}")

    np.save(features_dir / "X_train.npy", X_train)
    np.save(features_dir / "y_train.npy", y_train)
    np.save(features_dir / "X_val.npy", X_val)
    np.save(features_dir / "y_val.npy", y_val)
    np.save(features_dir / "scales_train.npy", scales_train)
    np.save(features_dir / "scales_val.npy", scales_val)
    print(f"\nSaved arrays -> {features_dir}")
    return X_train, y_train, X_val, y_val

if __name__ == "__main__":
    run()
