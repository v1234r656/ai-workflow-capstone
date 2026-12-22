#!/usr/bin/env python
"""
logger.py - csv log files for training and predictions

a new log file is started every month (e.g. logs/predict-2019-8.log);
with test=True the unit tests write to separate files (train-test.log, predict-test.log)
"""

import os
import csv
import time
import uuid
from datetime import date

LOG_DIR = "logs"


def log_file(kind, test=False):
    os.makedirs(LOG_DIR, exist_ok=True)
    today = date.today()
    name = f"{kind}-test.log" if test else f"{kind}-{today.year}-{today.month}.log"
    return os.path.join(LOG_DIR, name)


def write_row(path, header, row):
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(header)
        writer.writerow(row)


def update_train_log(country, data_shape, eval_error, runtime, model_version, test=False):
    write_row(log_file("train", test),
              ["unique_id", "timestamp", "country", "x_shape", "eval_error", "model_version", "runtime"],
              [uuid.uuid4(), time.time(), country, data_shape, eval_error, model_version, runtime])


def update_predict_log(country, target_date, y_pred, runtime, model_version, test=False):
    write_row(log_file("predict", test),
              ["unique_id", "timestamp", "country", "target_date", "y_pred", "model_version", "runtime"],
              [uuid.uuid4(), time.time(), country, target_date, y_pred, model_version, runtime])
