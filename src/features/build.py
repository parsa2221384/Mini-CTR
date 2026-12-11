"""The one feature module. Training, evaluation and (in Phase 2) the service all call build_features."""

import numpy as np
import pandas as pd

DEFAULT_PRIOR = 0.17


def column_keys(raw: pd.DataFrame, column: str) -> np.ndarray:
    """The values of a column as strings, with "" for a missing column or value."""
    if column not in raw.columns:
        return np.full(len(raw), "", dtype=object)
    return raw[column].astype("string").fillna("").to_numpy(dtype=object)


def lookup_counts(stats: pd.DataFrame, key_type: str, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The impressions and clicks of each key in the stats; a key that is not there has none."""
    table = stats.loc[stats["key_type"] == key_type].set_index("key")
    found = table[["imps", "clicks"]].reindex(keys)
    return found["imps"].fillna(0).to_numpy(dtype=np.int64), found["clicks"].fillna(0).to_numpy(dtype=np.int64)


def smooth(imps: np.ndarray, clicks: np.ndarray, prior: float, alpha: float) -> np.ndarray:
    """(clicks + alpha * prior) / (imps + alpha)."""
    return (clicks + alpha * prior) / (imps + alpha)


def build_features(raw: pd.DataFrame, stats: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Turns raw impressions into model input: one row per input row, in the same order."""
    alpha = params["alpha"]
    global_row = stats.loc[stats["key_type"] == "global"]
    if len(global_row) > 0 and global_row["imps"].iloc[0] > 0:
        prior = float(global_row["clicks"].iloc[0] / global_row["imps"].iloc[0])
    else:
        prior = DEFAULT_PRIOR
    publisher_imps, publisher_clicks = lookup_counts(
        stats=stats, key_type="publisher", keys=column_keys(raw, params["publisher_col"])
    )
    device_imps, device_clicks = lookup_counts(
        stats=stats, key_type="device_model", keys=column_keys(raw, "device_model")
    )
    return pd.DataFrame(
        {
            "ctr_publisher": smooth(publisher_imps, publisher_clicks, prior, alpha),
            "imps_publisher": publisher_imps,
            "ctr_device_model": smooth(device_imps, device_clicks, prior, alpha),
            "imps_device_model": device_imps,
            "ctr_global": np.full(len(raw), prior),
        }
    )
