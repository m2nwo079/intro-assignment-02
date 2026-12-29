from pathlib import Path

import pandas as pd

def load_data(cfg):
    cache_path = Path(cfg["data"]["cache_path"])

    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv(cfg["data"]["url"]).to_csv(cache_path, index=False)

    return pd.read_csv(cache_path, index_col="date", parse_dates=True)

# Split chronologically into train, validation, and test periods without shuffling
def split_data(df, cfg):
    hours_per_month = cfg["split"]["hours_per_month"]
    train_months, val_months, test_months = cfg["split"]["months"]

    train_end = train_months * hours_per_month
    val_end = train_end + val_months * hours_per_month
    test_end = val_end + test_months * hours_per_month

    return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:test_end]