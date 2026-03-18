"""
BigQuery Writer
Writes batch predictions to a BigQuery table for analytics and dashboarding.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from google.cloud import bigquery
from src.utils.config_loader import load_config


def get_or_create_table(client, dataset_id, table_id, schema):
    """Create BQ table if it doesn't exist."""
    table_ref = f"{client.project}.{dataset_id}.{table_id}"
    try:
        client.get_table(table_ref)
        print(f"Table {table_ref} already exists.")
    except Exception:
        table = bigquery.Table(table_ref, schema=schema)
        client.create_table(table)
        print(f"Created table {table_ref}")
    return table_ref


def run():
    config = load_config()
    predictions_dir = Path(config["paths"]["predictions"])
    gcp_project = "retail-demand-forecast-490603"
    dataset_id = "demand_forecasting"
    table_id = "predictions"

    print("Loading predictions...")
    preds = pd.read_csv(predictions_dir / "predictions.csv")

    # Add metadata columns
    preds["run_timestamp"] = datetime.utcnow().isoformat()
    preds["model_version"] = config["project"]["version"]

    print(f"Uploading {len(preds):,} rows to BigQuery...")

    client = bigquery.Client(project=gcp_project)

    schema = [
        bigquery.SchemaField("sequence_id", "INTEGER"),
        bigquery.SchemaField("mae", "FLOAT"),
        bigquery.SchemaField("rmse", "FLOAT"),
        bigquery.SchemaField("pred_day_1", "FLOAT"),
        bigquery.SchemaField("actual_day_1", "FLOAT"),
        bigquery.SchemaField("pred_day_7", "FLOAT"),
        bigquery.SchemaField("actual_day_7", "FLOAT"),
        bigquery.SchemaField("pred_day_14", "FLOAT"),
        bigquery.SchemaField("actual_day_14", "FLOAT"),
        bigquery.SchemaField("pred_day_28", "FLOAT"),
        bigquery.SchemaField("actual_day_28", "FLOAT"),
        bigquery.SchemaField("run_timestamp", "STRING"),
        bigquery.SchemaField("model_version", "STRING"),
    ]

    table_ref = get_or_create_table(client, dataset_id, table_id, schema)

    job_config = bigquery.LoadJobConfig(
        schema=schema,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE
    )

    job = client.load_table_from_dataframe(preds, table_ref, job_config=job_config)
    job.result()

    table = client.get_table(table_ref)
    print(f"\nSuccessfully uploaded {table.num_rows:,} rows to {table_ref}")
    print(f"Table size: {table.num_bytes / 1024 / 1024:.2f} MB")
    print(f"\nQuery your predictions in BigQuery:")
    print(f"  SELECT * FROM `{table_ref}` LIMIT 10")

    return table_ref


if __name__ == "__main__":
    run()
