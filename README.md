# AAVAIL Revenue Forecasting

Capstone project of the IBM AI Enterprise Workflow specialization.

## The business problem

AAVAIL managers need to forecast monthly revenue, but today they do it with their own methods, which take time and are not accurate enough. This project builds a service that, on any given day, forecasts the revenue of the **next 30 days**, for each of the ten countries with the highest revenue or for all countries combined. Each forecast comes with its expected error.

## What you will find in this repository

**Part 1 - Data investigation**
- `cslib.py` - reads the raw JSON files, fixes the inconsistent column names and builds daily time series
- `part1-eda.ipynb` - business opportunity, testable hypotheses, ideal data and exploratory analysis with visualizations

**Part 2 - Model iteration**
- `part2-models.ipynb` - comparison of a simple baseline with three models (linear regression, random forest, gradient boosting), using a time-based train/test split
- `model.py` - trains, saves and loads the selected model (one per country) and returns the forecasts

**Part 3 - Production**
- `app.py` - API with `train`, `predict` and `logs` endpoints
- `logger.py` - log files for every training and every prediction
- `unittests/` and `run-tests.py` - unit tests for the API, the model and the logging
- `Dockerfile` and `requirements.txt` - the container
- `monitoring.py` and `part3-monitoring.ipynb` - forecasts compared with actual revenue on new data, drift check and final report

**Data** (provided by the course)
- `cs-train/` - data used to train the models
- `cs-production/` - newer data used to simulate production

## How to run

### With Docker

```
docker build -t aavail-revenue .
docker run -p 8080:8080 aavail-revenue
```

The models are trained while the image is built, so the API is ready as soon as the container starts.

Run the unit tests inside the container:

```
docker run aavail-revenue python run-tests.py
```

### Without Docker

```
pip install -r requirements.txt
python run-tests.py
python app.py
```

### Using the API

Ask for a forecast (use `"all"` for all countries combined, or a country such as `"united_kingdom"`):

```
curl -X POST http://localhost:8080/predict -H "Content-Type: application/json" -d '{"country": "all", "year": 2019, "month": 8, "day": 1}'
```

The answer contains the forecast for the 30 days starting on that date (`y_pred`) and the expected error (`expected_error`).

Retrain the models and read a log file. Log files are named after the current year and month, for example `train-2026-12.log` and `predict-2026-12.log` in December 2026:

```
curl -X POST http://localhost:8080/train -H "Content-Type: application/json" -d '{}'
curl http://localhost:8080/logs/train-2026-12.log
```

Available countries: `all`, `united_kingdom`, `eire`, `germany`, `france`, `norway`, `spain`, `hong_kong`, `portugal`, `singapore`, `netherlands`.

## Main findings

- Revenue is highly concentrated: the UK alone generates most of it, so forecasts for the UK and for the total are much more reliable than for the smaller countries.
- A simple linear regression turned out to be the most robust model: it matches the baseline on the total and does better on the smaller countries. On the new data it beats the baseline for the total and for the UK.
- Monitoring shows that some countries can change quickly (for example Germany), which makes the forecasts drift. Retraining the models regularly is recommended.

More details are in the three notebooks.

## Peer review checklist

| # | Question | Where to look |
|---|---|---|
| 1 | Unit tests for the API | `unittests/ApiTests.py` |
| 2 | Unit tests for the model | `unittests/ModelTests.py` |
| 3 | Unit tests for the logging | `unittests/LoggerTests.py` |
| 4 | One script runs all the tests | `python run-tests.py` |
| 5 | Performance monitoring | `monitoring.py`, `part3-monitoring.ipynb` |
| 6 | Tests isolated from production models and logs | the tests use `test=True`: separate test models and test log files |
| 7 | Predictions for one country and for all countries | `predict` endpoint with a country name or `"all"` |
| 8 | Data ingestion as a function | `cslib.py` |
| 9 | Several models compared | `part2-models.ipynb` |
| 10 | EDA with visualizations | `part1-eda.ipynb` |
| 11 | Everything in a Docker image | `Dockerfile` |
| 12 | Model compared with a baseline in a visualization | `part2-models.ipynb`, `part3-monitoring.ipynb` |

Course instructions: https://github.com/aavail/ai-workflow-capstone
