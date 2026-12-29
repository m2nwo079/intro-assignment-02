from pathlib import Path

import pandas as pd

def load_data(cfg):
    cache_path = Path(cfg["data"]["cache_path"])

    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv(cfg["data"]["url"]).to_csv(cache_path, index=False)

    return pd.read_csv(cache_path, index_col="date", parse_dates=True)