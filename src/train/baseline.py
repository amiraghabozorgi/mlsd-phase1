"""DVC stage `baseline`: tune the backoff CTR on tune_day, save it to models/baseline, report NCE on eval_day."""

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from src.common.io import read_stats_day
from src.common.params import load_params, publisher_column
from src.evaluate.nce import evaluate, load_scored_day, score
from src.features.build import build_features
from src.train.model import MODELS_ROOT, save_model, write_train_info

MODEL_DIR = MODELS_ROOT / "baseline"
METRICS_PATH = Path("metrics/p1.json")


class BaselineModel(mlflow.pyfunc.PythonModel):
    """Backoff CTR: the smoothed CTR of the publisher, else of the device model, else the global CTR (see k)."""

    def __init__(self, k: int):
        # A publisher or device model needs at least k impressions in the stats for its own CTR to be used.
        self.k = k

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        """model_input is the output of build_features; returns one click probability per row."""
        device_or_global = np.where(
            model_input["device_model_imps"] >= self.k,
            model_input["device_model_ctr"],
            model_input["global_ctr"],
        )
        return np.where(
            model_input["publisher_imps"] >= self.k,
            model_input["publisher_ctr"],
            device_or_global,
        )


def tune(params: dict) -> tuple[BaselineModel, dict]:
    """The model and feature parameters (see build_features) with the lowest NCE on params.baseline.tune_day."""
    baseline = params["baseline"]
    day = baseline["tune_day"]
    publisher_col = publisher_column(params)
    raw, labels = load_scored_day(day, columns=[publisher_col, "device_model"])
    stats = read_stats_day(day)

    # Break exact NCE ties by the smaller k and then the smaller alpha.
    best = None
    for alpha in baseline["alpha_grid"]:
        features = build_features(raw, stats, {"publisher_col": publisher_col, "alpha": alpha})
        for k in baseline["k_grid"]:
            candidate = (score(BaselineModel(k), features, labels), k, alpha)
            if best is None or candidate < best:
                best = candidate
    if best is None:
        raise ValueError("the baseline tuning grids must contain at least one k and alpha")
    _, k, alpha = best
    return BaselineModel(k), {"publisher_col": publisher_col, "alpha": alpha}


def main() -> None:
    """Tunes, saves and scores the baseline, and writes metrics/p1.json."""
    params = load_params()
    model, feature_params = tune(params)
    save_model(model_dir=MODEL_DIR, python_model=model, feature_params=feature_params)
    # Both days are scored through the saved model, the way the registry will serve it.
    columns = [feature_params["publisher_col"], "device_model"]
    metrics = {
        "nce_tune_day": evaluate(model_dir=MODEL_DIR, day=params["baseline"]["tune_day"], columns=columns),
        "nce_eval_day": evaluate(model_dir=MODEL_DIR, day=params["baseline"]["eval_day"], columns=columns),
    }
    write_train_info(model_dir=MODEL_DIR, params={"k": model.k, **feature_params}, metrics=metrics)
    # The handout fixes this key: the NCE on day 4, which is eval_day.
    METRICS_PATH.parent.mkdir(exist_ok=True)
    METRICS_PATH.write_text(json.dumps({"baseline_nce_day4": metrics["nce_eval_day"]}, indent=2, sort_keys=True) + "\n")
    print(f"baseline: k={model.k} {feature_params} {metrics}")


if __name__ == "__main__":
    main()
