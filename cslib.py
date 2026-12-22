#!/usr/bin/env python
"""
cslib - data ingestion for the AAVAIL revenue case study
"""

import os
import pandas as pd

# the monthly json files don't always use the same column names
RENAME = {"total_price": "price", "StreamID": "stream_id", "TimesViewed": "times_viewed"}
COLUMNS = ["country", "customer_id", "invoice", "price", "stream_id",
           "times_viewed", "year", "month", "day"]


def fetch_data(data_dir):
    """
    read all the json files in data_dir into one clean DataFrame
    data_dir can also be a list of folders, e.g. ["cs-train", "cs-production"]
    """
    dirs = [data_dir] if isinstance(data_dir, str) else data_dir
    files = []
    for d in dirs:
        if not os.path.isdir(d):
            raise Exception("data dir not found: " + d)
        files += [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".json")]
    if not files:
        raise Exception("no json files in " + str(data_dir))

    months = []
    for f in sorted(files):
        df = pd.read_json(f).rename(columns=RENAME)
        if sorted(df.columns) != sorted(COLUMNS):
            raise Exception("unexpected columns in " + f)
        months.append(df)

    df = pd.concat(months, ignore_index=True)
    df["invoice"] = df["invoice"].astype(str).str.replace(r"\D", "", regex=True)  # 'C489449' -> '489449'
    df["invoice_date"] = pd.to_datetime(df[["year", "month", "day"]])
    return df.sort_values("invoice_date").reset_index(drop=True)


def convert_to_ts(df, country=None):
    """one row per day with revenue, invoices and views (days without sales = 0)"""
    days = pd.date_range(df["invoice_date"].min().replace(day=1), df["invoice_date"].max())
    if country:
        df = df[df["country"] == country]
    ts = df.groupby("invoice_date").agg(revenue=("price", "sum"),
                                       unique_invoices=("invoice", "nunique"),
                                       total_views=("times_viewed", "sum"))
    ts = ts.reindex(days, fill_value=0)
    ts.index.name = "date"
    return ts.reset_index()


def fetch_ts(data_dir, clean=False):
    """daily series for all countries ('all') + the top 10 countries, cached as csv"""
    dirs = [data_dir] if isinstance(data_dir, str) else data_dir
    cache = os.path.join("ts-data", "_".join(os.path.basename(os.path.normpath(d)) for d in dirs))
    if os.path.exists(cache) and os.listdir(cache) and not clean:
        return {f[3:-4]: pd.read_csv(os.path.join(cache, f)) for f in os.listdir(cache)}

    df = fetch_data(data_dir)
    top10 = df.groupby("country")["price"].sum().nlargest(10).index
    ts = {"all": convert_to_ts(df)}
    for country in top10:
        ts[country.lower().replace(" ", "_")] = convert_to_ts(df, country)

    os.makedirs(cache, exist_ok=True)
    for name, data in ts.items():
        data.to_csv(os.path.join(cache, "ts-" + name + ".csv"), index=False)
    return ts


def engineer_features(df, training=True):
    """
    turn a daily series (from fetch_ts) into features X and target y

    target: revenue of the next 30 days (that day included)
    features: revenue of the previous 7/14/30/70 days, revenue of the same
    30 days one year earlier, average invoices and views of the last 30 days
    training=True drops the last 30 days, where the target is not complete
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    revenue = df["revenue"]
    next_30 = revenue.rolling(30).sum().shift(-29)

    X = pd.DataFrame(index=df.index)
    X["previous_7"] = revenue.rolling(7, min_periods=1).sum().shift(1)
    X["previous_14"] = revenue.rolling(14, min_periods=1).sum().shift(1)
    X["previous_30"] = revenue.rolling(30, min_periods=1).sum().shift(1)
    X["previous_70"] = revenue.rolling(70, min_periods=1).sum().shift(1)
    X["previous_year"] = next_30.shift(365)
    X["recent_invoices"] = df["unique_invoices"].rolling(30, min_periods=1).mean().shift(1)
    X["recent_views"] = df["total_views"].rolling(30, min_periods=1).mean().shift(1)
    X = X.fillna(0)

    keep = X["previous_70"] > 0   # skip the first days, before any sale
    X, y = X[keep], next_30[keep]
    if training:
        X, y = X.iloc[:-30], y.iloc[:-30]

    dates = X.index.values.astype("datetime64[D]")
    return X.reset_index(drop=True), y.values, dates

if __name__ == "__main__":
    for name, data in fetch_ts("cs-train", clean=True).items():
        print(name, data.shape)
