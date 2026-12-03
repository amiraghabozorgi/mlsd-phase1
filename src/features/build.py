"""The one feature module. Training, evaluation and (in Phase 2) the service all call build_features."""

import pandas as pd


def build_features(raw: pd.DataFrame, stats: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Turns raw impressions into model input: one row per input row, in the same order."""
    global_counts = stats.loc[stats["key_type"].eq("global") & stats["key"].eq("all"), ["imps", "clicks"]]
    imps, clicks = global_counts.sum()
    prior = float(clicks / imps) if imps else 0.5
    alpha = params["alpha"]

    features = {"global_ctr": prior}
    for key_type, column in (("publisher", params["publisher_col"]), ("device_model", "device_model")):
        counts = stats.loc[stats["key_type"].eq(key_type)].set_index("key")
        smoothed_ctr = (counts["clicks"] + alpha * prior) / (counts["imps"] + alpha)
        if column in raw:
            # JSON fields may contain lists or dictionaries. Only strings can match the stats keys.
            keys = raw[column].map(lambda value: value if isinstance(value, str) else None)
            features[f"{key_type}_imps"] = keys.map(counts["imps"]).fillna(0).astype("int64")
            features[f"{key_type}_ctr"] = keys.map(smoothed_ctr).fillna(prior)
        else:
            features[f"{key_type}_imps"] = 0
            features[f"{key_type}_ctr"] = prior
    return pd.DataFrame(features, index=raw.index)
