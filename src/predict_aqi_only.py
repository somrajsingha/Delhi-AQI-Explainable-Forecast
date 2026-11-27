"""Forecast Delhi's daily 4 p.m. CPCB bulletin AQI from past bulletin values."""

import argparse
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluate import get_aqi_category_6


def build_features(aqi: pd.Series) -> pd.DataFrame:
    features = aqi.to_frame("aqi")
    for lag in (1, 2, 3, 7):
        features[f"lag_{lag}"] = aqi.shift(lag)
    for window in (3, 7):
        features[f"mean_{window}"] = aqi.rolling(window).mean()
    phase = 2 * np.pi * (aqi.index.dayofyear - 1) / 365.25
    for harmonic in (1, 2):
        features[f"season_sin_{harmonic}"] = np.sin(harmonic * phase)
        features[f"season_cos_{harmonic}"] = np.cos(harmonic * phase)
    return features


def forecast(aqi: pd.Series, as_of: pd.Timestamp) -> pd.DataFrame:
    if as_of not in aqi.index:
        raise ValueError(f"No bulletin AQI is available for {as_of.date()}.")
    aqi = aqi.sort_index().loc[:as_of].asfreq("D")
    features = build_features(aqi)
    issue_row = features.loc[[as_of]]
    if issue_row.isna().any(axis=None):
        raise ValueError("The eight calendar days through the issue date must have AQI values.")

    validation_start = pd.Timestamp(year=as_of.year - 2, month=1, day=1)
    test_start = pd.Timestamp(year=as_of.year - 1, month=1, day=1)
    results = []
    for horizon in range(1, 6):
        offset = timedelta(days=horizon)
        rows = features.assign(target=aqi.shift(-horizon)).dropna()
        target_dates = rows.index + offset
        train = rows.loc[target_dates < validation_start]
        validation = rows.loc[(rows.index >= validation_start) & (target_dates < test_start)]
        test = rows.loc[rows.index >= test_start]
        if train.empty or validation.empty or test.empty:
            raise ValueError("The bulletin history must cover the training, validation, and test periods.")

        model = make_pipeline(StandardScaler(), Ridge(alpha=10))
        model.fit(train[features.columns], train["target"])
        validation_predictions = np.clip(model.predict(validation[features.columns]), 0, 500)
        ridge_validation_mae = mean_absolute_error(validation["target"], validation_predictions)
        persistence_validation_mae = mean_absolute_error(validation["target"], validation["aqi"])
        use_ridge = ridge_validation_mae < persistence_validation_mae

        pretest = rows.loc[target_dates < test_start]
        model.fit(pretest[features.columns], pretest["target"])
        test_predictions = np.clip(model.predict(test[features.columns]), 0, 500)
        ridge_test_mae = mean_absolute_error(test["target"], test_predictions)
        persistence_test_mae = mean_absolute_error(test["target"], test["aqi"])

        model.fit(rows[features.columns], rows["target"])
        prediction = float(np.clip(model.predict(issue_row)[0], 0, 500)) if use_ridge else float(aqi.loc[as_of])
        results.append({
            "issued_date": as_of.date(),
            "target_date": (as_of + offset).date(),
            "horizon_days": horizon,
            "method": "Ridge" if use_ridge else "Persistence",
            "forecast_aqi": round(prediction, 1),
            "category": get_aqi_category_6(round(prediction)),
            "persistence_aqi": float(aqi.loc[as_of]),
            "test_days": len(test),
            "ridge_test_mae": round(ridge_test_mae, 2),
            "persistence_test_mae": round(persistence_test_mae, 2),
        })
    return pd.DataFrame(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV containing date and aqi columns.")
    parser.add_argument("--date", required=True, help="Last bulletin date available, in YYYY-MM-DD format.")
    parser.add_argument("--output", type=Path, required=True, help="Destination for the forecast CSV.")
    args = parser.parse_args()

    history = pd.read_csv(args.input, usecols=["date", "aqi"], parse_dates=["date"])
    if history["date"].duplicated().any() or not history["aqi"].dropna().between(0, 500).all():
        parser.error("History must contain unique dates and AQI values in the 0–500 range.")
    result = forecast(history.set_index("date")["aqi"], pd.Timestamp(args.date))
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
