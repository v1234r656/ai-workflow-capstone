#!/usr/bin/env python
"""
model.py - revenue forecasting models (one per country + 'all')

model_train()   trains and saves a model for every series
model_load()    loads the saved model of one country
model_predict() forecasts the revenue of the 30 days starting on a given date
"""

import os
import time
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from cslib import fetch_ts, engineer_features
from logger import update_train_log, update_predict_log

MODEL_DIR = "models"
MODEL_VERSION = "0.1"

# predictions can use training and production data (more recent dates)
PREDICT_DATA = ["cs-train", "cs-production"]

# 'previous_year' is left out on purpose (see the part 2 notebook)
FEATURES = ["previous_7", "previous_14", "previous_30", "previous_70",
            "recent_invoices", "recent_views"]


def model_path(country, test=False):
    prefix = "test" if test else "sl"
    return os.path.join(MODEL_DIR, f"{prefix}-{country}-{MODEL_VERSION}.joblib")


def model_train(data_dir="cs-train", test=False):
    """
    train one model for 'all' and one for each of the top 10 countries.
    test=True saves separate 'test-' models, only for 'all' and the UK (faster)
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    for country, df in fetch_ts(data_dir).items():
        if test and country not in ["all", "united_kingdom"]:
            continue

        start = time.time()
        X, y, dates = engineer_features(df)
        X = X[FEATURES]

        # expected error: train without the last 6 months, then test on them
        cut = dates[-1] - np.timedelta64(180, "D")
        train = dates < cut - np.timedelta64(30, "D")
        test_period = dates >= cut
        model = LinearRegression().fit(X[train], y[train])
        error = mean_absolute_error(y[test_period], model.predict(X[test_period]))

        # final model: all the data
        model = LinearRegression().fit(X, y)
        joblib.dump({"model": model, "error": error}, model_path(country, test))
        update_train_log(country, X.shape, round(error, 2), round(time.time() - start, 3), MODEL_VERSION, test)
        print(f"... trained {country}, expected error {error:.0f}")


def model_load(country, test=False):
    path = model_path(country, test)
    if not os.path.exists(path):
        raise Exception(f"no model for '{country}', run model_train() first")
    return joblib.load(path)


def model_predict(country, year, month, day, data_dir=PREDICT_DATA, test=False):
    """forecast the revenue of the 30 days starting on year-month-day"""
    start = time.time()
    saved = model_load(country, test)
    X, y, dates = engineer_features(fetch_ts(data_dir)[country], training=False)

    target = np.datetime64(f"{int(year)}-{int(month):02d}-{int(day):02d}")
    if target not in dates:
        raise Exception(f"date {target} outside the data ({dates[0]} - {dates[-1]})")

    row = X[FEATURES][dates == target]
    y_pred = max(saved["model"].predict(row)[0], 0)   # revenue can't be negative

    update_predict_log(country, str(target), round(y_pred, 2), round(time.time() - start, 3), MODEL_VERSION, test)
    return {"country": country,
            "date": str(target),
            "y_pred": round(float(y_pred), 2),
            "expected_error": round(float(saved["error"]), 2)}


if __name__ == "__main__":
    model_train()
