#!/usr/bin/env python
"""
app.py - Flask API for the revenue forecasts

POST /train            {"test": false}                                        -> trains the models
POST /predict          {"country": "all", "year": 2019, "month": 8, "day": 1} -> 30-day forecast
GET  /logs/<filename>  -> content of one log file
"""

import os
from flask import Flask, jsonify, request, send_from_directory

from model import model_train, model_predict
from logger import LOG_DIR

app = Flask(__name__)


@app.route("/train", methods=["POST"])
def train():
    query = request.get_json(silent=True) or {}
    model_train(test=bool(query.get("test", False)))
    return jsonify(True)


@app.route("/predict", methods=["POST"])
def predict():
    query = request.get_json(silent=True) or {}
    try:
        result = model_predict(query["country"], query["year"], query["month"], query["day"],
                               test=bool(query.get("test", False)))
    except Exception as e:
        return jsonify({"error": "invalid request: " + str(e)}), 400
    return jsonify(result)


@app.route("/logs/<filename>", methods=["GET"])
def logs(filename):
    if not os.path.exists(os.path.join(LOG_DIR, filename)):
        return jsonify({"error": f"log file '{filename}' not found"}), 404
    return send_from_directory(os.path.abspath(LOG_DIR), filename)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
