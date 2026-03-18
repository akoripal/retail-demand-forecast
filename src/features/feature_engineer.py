import pandas as pd
import numpy as np
from pathlib import Path
from src.utils.config_loader import load_config

def run():
    config = load_config()
    processed_dir = Path(config["paths"]["processed_data"])
    features_dir = Path(config["paths"]["features_data"])
    features_dir.mkdir(parents=True, exist_ok=True)

    print("Loading processed data...")
    df = pd.read_parquet(processed_dir / "sales_processed.parquet")
    df = df.sort_values(["id", "date"]).reset_index(drop=True)
    print(f"Loaded: {df.shape}")

    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_trend_features(df)
    df = add_calendar_features(df)
    df = add_price_features(df)
    df = encode_categoricals(df)

    max_lag = 364
    before = len(df)
    df = df.dropna(subset=[f"sales_lag_{max_lag}"]).reset_index(drop=True)
    print(f"Dropped {before - len(df)} rows with NaN lags")

    output_path = features_dir / "features.parquet"
    df.to_parquet(output_path, index=False)

    feat_cols = [c for c in df.columns if c not in ["id","date","sales","split","d"]]
    print(f"\nSaved -> {output_path}")
    print(f"Final shape: {df.shape}")
    print(f"Feature columns ({len(feat_cols)}): {feat_cols}")
    return df

def add_lag_features(df):
    print("Adding lag features...")
    for lag in [7, 14, 28, 56, 364]:
        df[f"sales_lag_{lag}"] = (
            df.groupby("id")["sales"].shift(lag).astype(np.float32)
        )
    return df

def add_rolling_features(df):
    print("Adding rolling features...")
    for window in [7, 28]:
        shifted = df.groupby("id")["sales"].shift(1)
        df[f"sales_roll_mean_{window}"] = (
            shifted.groupby(df["id"])
            .transform(lambda x: x.rolling(window, min_periods=1).mean())
            .astype(np.float32)
        )
        df[f"sales_roll_std_{window}"] = (
            shifted.groupby(df["id"])
            .transform(lambda x: x.rolling(window, min_periods=1).std())
            .fillna(0)
            .astype(np.float32)
        )
    return df

def add_trend_features(df):
    print("Adding trend features...")

    def rolling_slope(x):
        slopes = np.full(len(x), np.nan)
        arr = x.values
        for i in range(28, len(arr)):
            window = arr[i-28:i]
            if np.any(~np.isnan(window)):
                t = np.arange(28)
                valid = ~np.isnan(window)
                if valid.sum() > 2:
                    slopes[i] = np.polyfit(t[valid], window[valid], 1)[0]
        return pd.Series(slopes, index=x.index)

    print("  Computing 28d trend slope (this may take a minute)...")
    df["sales_trend_28"] = (
        df.groupby("id")["sales"]
        .apply(rolling_slope)
        .reset_index(level=0, drop=True)
        .astype(np.float32)
    )

    df["yoy_ratio"] = (
        (df["sales_roll_mean_28"] + 1e-6) /
        (df["sales_lag_364"].fillna(0) + 1e-6)
    ).clip(0, 10).astype(np.float32)

    return df

def add_calendar_features(df):
    print("Adding calendar features...")
    df["day_of_week"] = df["date"].dt.dayofweek.astype(np.int8)
    df["day_of_month"] = df["date"].dt.day.astype(np.int8)
    df["month"] = df["date"].dt.month.astype(np.int8)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(np.int8)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7).astype(np.float32)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7).astype(np.float32)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12).astype(np.float32)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12).astype(np.float32)
    df["has_event"] = (~df["event_name_1"].isna()).astype(np.int8)
    for col in ["snap_CA", "snap_TX", "snap_WI"]:
        if col in df.columns:
            df[col] = df[col].astype(np.int8)
    return df

def add_price_features(df):
    print("Adding price features...")
    df["sell_price"] = df["sell_price"].astype(np.float32)
    df["price_lag_1w"] = (
        df.groupby("id")["sell_price"].shift(7).astype(np.float32)
    )
    df["price_pct_change"] = (
        (df["sell_price"] - df["price_lag_1w"]) / (df["price_lag_1w"] + 1e-6)
    ).astype(np.float32)
    store_mean = df.groupby(["store_id", "item_id"])["sell_price"].transform("mean")
    df["price_vs_mean"] = (df["sell_price"] / (store_mean + 1e-6)).astype(np.float32)
    return df

def encode_categoricals(df):
    print("Encoding categoricals...")
    for col in ["item_id", "dept_id", "cat_id", "store_id", "state_id"]:
        if col in df.columns:
            df[f"{col}_enc"] = pd.factorize(df[col])[0].astype(np.int16)
    return df

if __name__ == "__main__":
    run()
    