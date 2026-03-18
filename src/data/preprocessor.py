import pandas as pd
import numpy as np
from pathlib import Path
from src.utils.config_loader import load_config

def load_config_and_paths():
    config = load_config()
    raw_dir = Path(config["paths"]["raw_data"])
    processed_dir = Path(config["paths"]["processed_data"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    return config, raw_dir, processed_dir

def load_raw_data(config, raw_dir):
    print("Loading raw CSVs...")
    sales = pd.read_csv(raw_dir / config["data"]["sales_file"])
    calendar = pd.read_csv(raw_dir / config["data"]["calendar_file"])
    prices = pd.read_csv(raw_dir / config["data"]["prices_file"])

    if config["data"]["dev_mode"]:
        stores = config["data"]["dev_stores"]
        n = config["data"]["dev_items_per_store"]
        print(f"DEV MODE: stores={stores}, {n} items each")
        sales = sales[sales["store_id"].isin(stores)]
        sales = sales.groupby("store_id").head(n).reset_index(drop=True)

    print(f"Sales: {sales.shape}, Calendar: {calendar.shape}, Prices: {prices.shape}")
    return sales, calendar, prices

def melt_sales(sales):
    print("Melting wide -> long format...")
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    df = sales.melt(id_vars=id_cols, value_vars=day_cols,
                    var_name="d", value_name="sales")
    df["sales"] = df["sales"].astype(np.float32)
    print(f"Long format shape: {df.shape}")
    return df

def merge_calendar(df, calendar):
    print("Merging calendar...")
    cal_cols = ["d", "date", "wm_yr_wk", "weekday", "wday", "month", "year",
                "event_name_1", "event_type_1", "snap_CA", "snap_TX", "snap_WI"]
    df = df.merge(calendar[cal_cols], on="d", how="left")
    df["date"] = pd.to_datetime(df["date"])
    return df

def merge_prices(df, prices):
    print("Merging prices...")
    df = df.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    df["sell_price"] = df.groupby("id")["sell_price"].ffill().bfill()
    return df

def create_splits(df, config):
    print("Creating train/val/test splits...")
    val_days = config["preprocessing"]["validation_days"]
    test_days = config["preprocessing"]["test_days"]
    max_date = df["date"].max()
    test_start = max_date - pd.Timedelta(days=test_days - 1)
    val_start = test_start - pd.Timedelta(days=val_days)

    df["split"] = "train"
    df.loc[df["date"] >= val_start, "split"] = "val"
    df.loc[df["date"] >= test_start, "split"] = "test"

    print(df["split"].value_counts().to_string())
    return df

def run():
    config, raw_dir, processed_dir = load_config_and_paths()
    sales, calendar, prices = load_raw_data(config, raw_dir)
    df = melt_sales(sales)
    df = merge_calendar(df, calendar)
    df = merge_prices(df, prices)
    df = create_splits(df, config)

    output_path = processed_dir / "sales_processed.parquet"
    df.to_parquet(output_path, index=False)
    print(f"\nSaved -> {output_path}")
    print(f"Final shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    return df

if __name__ == "__main__":
    run()
