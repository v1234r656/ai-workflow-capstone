#!/usr/bin/env python
"""
monitoring.py - post-production checks on the new data (cs-production)

compare_with_actual()  forecasts every new day and compares it with the revenue that really came in
check_drift()          flags the new days that look different from the training data
"""

import numpy as np
import pandas as pd
from sklearn.covariance import EllipticEnvelope

from cslib import fetch_ts, engineer_features
from model import model_predict, FEATURES, PREDICT_DATA

NEW_DATA_START = np.datetime64("2019-08-01")


def compare_with_actual(country="all"):
    """one forecast per new day (written to the predict log), next to the actual revenue and the baseline"""
    X, y, dates = engineer_features(fetch_ts(PREDICT_DATA)[country])   # only days with a complete 30-day actual

    rows = []
    for i in np.where(dates >= NEW_DATA_START)[0]:
        day = pd.Timestamp(dates[i])
        forecast = model_predict(country, day.year, day.month, day.day)
        rows.append({"date": day,
                     "actual": y[i],
                     "predicted": forecast["y_pred"],
                     "baseline": X["previous_30"].iloc[i]})
    return pd.DataFrame(rows).set_index("date")


def check_drift(country="all"):
    """
    novelty detection: an outlier detector trained on the training days
    flags the new days that look unusual (about 5% of the training days by design)
    """
    X_train, _, _ = engineer_features(fetch_ts("cs-train")[country])
    X_all, _, dates = engineer_features(fetch_ts(PREDICT_DATA)[country], training=False)
    X_new = X_all[dates >= NEW_DATA_START]

    detector = EllipticEnvelope(contamination=0.05, random_state=42).fit(X_train[FEATURES])
    unusual = (detector.predict(X_new[FEATURES]) == -1).mean() * 100
    return {"unusual new days (%)": round(unusual)}


if __name__ == "__main__":

    results = compare_with_actual("all")
    error = (results["predicted"] - results["actual"]).abs().mean()
    print("days checked:", len(results), "| average error: {:.0f}".format(error))
    print(check_drift("all"))
