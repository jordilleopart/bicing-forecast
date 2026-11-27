"""Time-based split, baselines, LightGBM models and their evaluation.

Run with:  uv run python -m bicing.model           # train and score on validation
           uv run python -m bicing.model --test    # also score the untouched test set
           uv run python -m bicing.model --horizon 60
"""

import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from bicing.features import FEATURES, HORIZONS, TZ, build_features

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "data" / "models"
REPORT_DIR = ROOT / "data" / "reports"

PARAMS = {
    "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 200,
    "feature_fraction": 0.9, "bagging_fraction": 0.8, "bagging_freq": 1,
    "seed": 42, "verbosity": -1,
}
# Event name -> (column holding the count at the target time, column holding it now).
# The station is empty or full when that count is zero.
EVENTS = {"empty": ("target", "bikes_now"), "full": ("target_docks", "docks_now")}

# Inclusive local dates of the moment being predicted. Never split these data randomly.
SPLITS = {
    "train": ("2026-07-01", "2026-09-30"),
    "validation": ("2026-10-06", "2026-10-18"),
    "test": ("2026-10-19", "2026-10-31"),
}


def split_by_time(data: pd.DataFrame, splits: dict = SPLITS) -> dict[str, pd.DataFrame]:
    """Rows with a known target, divided by the local date of the target."""
    known = data[data.target.notna()]
    local = known.target_time.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    return {name: known[local.between(start, end)] for name, (start, end) in splits.items()}


def persistence(data: pd.DataFrame) -> pd.Series:
    """Baseline 1: later there will be as many bikes as now."""
    return data.bikes_now


def _calendar_keys(data: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "station_id": data.station_id,
        "day": data.weekday.where(data.is_holiday == 0, 6),  # holidays count as Sundays
        "hour": data.hour.astype("int8"),
    })


class HistoricalAverage:
    """Baseline 2: the station's training average for this weekday and hour.

    Unseen combinations fall back to the station-hour, station and overall averages.
    """

    LEVELS = (["station_id", "day", "hour"], ["station_id", "hour"], ["station_id"])

    def fit(self, train: pd.DataFrame) -> "HistoricalAverage":
        frame = _calendar_keys(train).assign(target=train.target)
        self.tables = [frame.groupby(keys).target.mean().rename("mean").reset_index() for keys in self.LEVELS]
        self.overall = float(train.target.mean())
        return self

    def predict(self, data: pd.DataFrame) -> pd.Series:
        keys = _calendar_keys(data)
        prediction = pd.Series(float("nan"), index=data.index)
        for level, table in zip(self.LEVELS, self.tables):
            values = keys[level].merge(table, on=level, how="left")["mean"]
            prediction = prediction.fillna(pd.Series(values.to_numpy(), index=data.index))
        return prediction.fillna(self.overall)


def mae_report(data: pd.DataFrame, predictions: dict[str, pd.Series]) -> pd.DataFrame:
    """Mean absolute error of each prediction, overall and per local hour of the target."""
    errors = pd.DataFrame({name: (values - data.target).abs() for name, values in predictions.items()})
    by_hour = errors.groupby(data.hour.astype(int)).mean()
    overall = errors.mean().to_frame("all").T
    return pd.concat([overall, by_hour])


def suffix(horizon: int) -> str:
    """File name ending; the 30-minute files keep their original names."""
    return "" if horizon == 30 else f"_{horizon}"


def load_features(horizon: int = 30) -> pd.DataFrame:
    table_path = PROCESSED / "availability_15min.parquet"
    weather_path = PROCESSED / "weather_hourly.parquet"
    for path, command in ((table_path, "python -m bicing.data"), (weather_path, "python scripts/download_weather.py")):
        if not path.exists():
            sys.exit(f"ERROR: missing {path.name}. Run: uv run {command}")
    columns = ["station_id", "time", "num_bikes_available", "num_docks_available", "capacity"]
    table = pd.read_parquet(table_path, columns=columns)
    return build_features(table, pd.read_parquet(weather_path), horizon)


def fit_booster(train: pd.DataFrame, validation: pd.DataFrame, label, objective: str,
                metric: str, rounds: int = 3000) -> lgb.Booster:
    """Train on `train`; stop adding trees when the validation score stops improving."""
    train_set = lgb.Dataset(train[FEATURES], label=label(train), categorical_feature=["station_id"])
    valid_set = lgb.Dataset(validation[FEATURES], label=label(validation), reference=train_set)
    return lgb.train(
        PARAMS | {"objective": objective, "metric": metric}, train_set, num_boost_round=rounds,
        valid_sets=[valid_set],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)],
    )


def train_models(train: pd.DataFrame, validation: pd.DataFrame, rounds: int = 3000) -> dict[str, lgb.Booster]:
    # The bike model predicts the CHANGE until the target time: "same as now" is its starting point,
    # and it only has to learn the corrections. L1 loss matches the MAE we report.
    models = {"bikes": fit_booster(train, validation, lambda d: d.target - d.bikes_now, "l1", "l1", rounds)}
    for event, (future, _) in EVENTS.items():
        models[event] = fit_booster(train, validation, lambda d, c=future: (d[c] == 0).astype(int),
                                    "binary", "binary_logloss", rounds)
    return models


def predict_bikes(model: lgb.Booster, data: pd.DataFrame) -> pd.Series:
    """Current count plus predicted change, kept between zero and the station's size."""
    raw = data.bikes_now + model.predict(data[FEATURES])
    upper = data[["capacity", "bikes_now"]].max(axis=1)
    return raw.clip(lower=0, upper=upper)


def save_models(models: dict[str, lgb.Booster], horizon: int = 30) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        model.save_model(MODEL_DIR / f"{name}{suffix(horizon)}.txt", num_iteration=model.best_iteration)


def load_models(horizon: int = 30) -> dict[str, lgb.Booster]:
    paths = {name: MODEL_DIR / f"{name}{suffix(horizon)}.txt" for name in ("bikes", *EVENTS)}
    if not all(path.exists() for path in paths.values()):
        raise FileNotFoundError(f"No {horizon}-minute models. Run: uv run python -m bicing.model --horizon {horizon}")
    return {name: lgb.Booster(model_file=path) for name, path in paths.items()}


def evaluate_bikes(model, history, data: pd.DataFrame, split: str, horizon: int) -> None:
    predictions = {
        "model": predict_bikes(model, data),
        "same as now": persistence(data),
        "historical average": history.predict(data),
    }
    report = mae_report(data, predictions)
    overall = report.loc["all"]
    gain = 1 - overall["model"] / overall["same as now"]
    print(f"\n=== {split}: MAE in bikes ===")
    print(overall.round(3).to_string())
    print(f"model error vs 'same as now': {gain:.1%} lower")
    print("\nby local hour of the predicted moment:")
    print(report.drop(index="all").round(3).to_string())

    errors = pd.DataFrame({name: (values - data.target).abs() for name, values in predictions.items()})
    stations = errors.groupby(data.station_id).mean()
    better = (stations["model"] < stations["same as now"]).mean()
    print(f"\nstations where the model beats 'same as now': {better:.1%}")
    print("10 stations with the largest model error:")
    print(stations.nlargest(10, "model").round(3).to_string())

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(REPORT_DIR / f"{split}_mae_by_hour{suffix(horizon)}.csv")
    stations.to_csv(REPORT_DIR / f"{split}_mae_by_station{suffix(horizon)}.csv")
    plot_hours(report.drop(index="all"), split, horizon)


def plot_hours(by_hour: pd.DataFrame, split: str, horizon: int) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name, color in (("model", "#257de0"), ("same as now", "#f47230")):
        ax.plot(by_hour.index.astype(int), by_hour[name], label=name, color=color, linewidth=2)
    ax.set(title=f"{horizon}-minute forecast error by hour ({split})", xlabel="Hour of day",
           ylabel="MAE (bikes)", xticks=range(0, 24, 2), ylim=(0, None))
    ax.grid(color="#e7e7e7")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(REPORT_DIR / f"{split}_mae_by_hour{suffix(horizon)}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_events(models, train: pd.DataFrame, data: pd.DataFrame, split: str, horizon: int) -> None:
    """Brier score (lower is better) and average precision (higher is better)."""
    for event, (future, now) in EVENTS.items():
        truth = (data[future] == 0).astype(int)
        # Baselines: how often the event followed in training, given the current state ...
        rate = (train[future] == 0).groupby(train[now] == 0).mean()
        # ... or given the station, weekday and hour.
        history = HistoricalAverage().fit(train.assign(target=(train[future] == 0).astype("float32")))
        predictions = {
            "model": pd.Series(models[event].predict(data[FEATURES]), index=data.index),
            "same as now": (data[now] == 0).map(rate).astype(float),
            "historical rate": history.predict(data),
        }
        # The useful warning case: stations that are not yet empty (or full).
        not_yet = data[now] > 0
        table = pd.DataFrame({
            name: {
                "Brier": brier_score_loss(truth, p),
                "avg precision": average_precision_score(truth, p),
                f"avg precision, not {event} now": average_precision_score(truth[not_yet], p[not_yet]),
            }
            for name, p in predictions.items()
        }).T
        print(f"\n=== {split}: probability of being {event} in {horizon} min ===")
        print(f"happens in {truth.mean():.1%} of rows ({truth[not_yet].mean():.1%} when not {event} now)")
        print(table.round(4).to_string())
        bins = pd.cut(predictions["model"], [0, 0.05, 0.2, 0.4, 0.6, 0.8, 1], include_lowest=True)
        calibration = pd.DataFrame({"predicted": predictions["model"], "observed": truth}).groupby(
            bins, observed=True).agg(predicted=("predicted", "mean"), observed=("observed", "mean"),
                                     rows=("observed", "size"))
        print("calibration (predicted should be close to observed):")
        print(calibration.round(3).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="also score the test set (do this once, at the end)")
    parser.add_argument("--horizon", type=int, choices=sorted(HORIZONS), default=30, help="minutes ahead")
    args = parser.parse_args()
    matplotlib.use("Agg")

    parts = split_by_time(load_features(args.horizon))
    print(f"forecasting {args.horizon} minutes ahead")
    for name, part in parts.items():
        print(f"{name:11s} {len(part):>10,} rows   {SPLITS[name][0]} to {SPLITS[name][1]}")
    print("\ntraining (a few minutes)...")
    models = train_models(parts["train"], parts["validation"])
    save_models(models, args.horizon)
    print("trees used:", {name: model.best_iteration for name, model in models.items()})
    importance = pd.Series(models["bikes"].feature_importance("gain"), index=FEATURES)
    print("\nbike model, share of total gain per feature:")
    print((importance / importance.sum()).sort_values(ascending=False).round(3).to_string())

    history = HistoricalAverage().fit(parts["train"])
    for split in ["validation", "test"] if args.test else ["validation"]:
        evaluate_bikes(models["bikes"], history, parts[split], split, args.horizon)
        evaluate_events(models, parts["train"], parts[split], split, args.horizon)
    print(f"\nmodels saved to {MODEL_DIR}, reports to {REPORT_DIR}")


if __name__ == "__main__":
    main()
