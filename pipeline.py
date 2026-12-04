"""Spark pipeline: load -> clean -> join -> window features.
Used by 01_data_prep_spark.py and 03_performance_spark.py."""
import math
import os

from pyspark.sql import SparkSession, Window, functions as F

import config as cfg


def get_spark(master="local[*]", app="pm25-bc"):
    spark = (
        SparkSession.builder.master(master).appName(app)
        .config("spark.driver.memory", cfg.DRIVER_MEMORY)
        .config("spark.sql.shuffle.partitions", str(cfg.SHUFFLE_PARTITIONS))
        # UTC avoids daylight-saving gaps: the data is in Pacific STANDARD time all year.
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.ansi.enabled", "false")   # blank strings become null instead of errors
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def read_var(spark, var, years):
    """Read one variable (e.g. PM25) for the given years as one Spark DataFrame."""
    paths = [str(cfg.DATA_DIR / str(y) / f"{var}.csv") for y in years]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"Missing files (check PM25_DATA_DIR): {missing[:3]}")
    df = spark.read.csv(paths, header=True)
    return df.select(
        F.col("DATE_PST").cast("timestamp").alias("ts"),
        F.col("EMS_ID").cast("string").alias("EMS_ID"),
        F.col("STATION_NAME").cast("string").alias("STATION_NAME"),
        F.col("REGION").cast("string").alias("REGION"),
        F.col("RAW_VALUE").cast("double").alias("value"),
    )


def clean(df, key):
    """Drop missing values, set tiny negatives to 0, keep ONE value per station-hour (average)."""
    return (
        df.filter(F.col("ts").isNotNull() & F.col("value").isNotNull() & F.col(key).isNotNull())
        .withColumn("value", F.greatest(F.col("value"), F.lit(0.0)))
        .groupBy(F.col(key).alias("sid"), "ts")
        .agg(F.avg("value").alias("value"))
    )


def _ids(df, col):
    return {r[0] for r in df.select(col).distinct().collect() if r[0] is not None}


def choose_key(pm_raw, temp_raw):
    """PM2.5 and weather may use different station IDs. Pick the column that matches most stations."""
    best, best_n, report = None, -1, {}
    for key in ("EMS_ID", "STATION_NAME"):
        n = len(_ids(pm_raw, key) & _ids(temp_raw, key))
        report[key] = n
        if n > best_n:
            best, best_n = key, n
    return best, report


def build_features(spark, years):
    """Returns (features_df, stages). Everything stays lazy until an action is called."""
    pm_raw = read_var(spark, "PM25", years)
    wx_raw = {v: read_var(spark, v, years) for v in cfg.WEATHER_VARS}
    key, key_report = choose_key(pm_raw, wx_raw["TEMP_MEAN"])

    pm = clean(pm_raw, key)
    wx = {v: clean(wx_raw[v], key).withColumnRenamed("value", v) for v in cfg.WEATHER_VARS}

    # Keep stations that have PM2.5 AND at least temperature and humidity
    keep = _ids(pm, "sid") & _ids(wx["TEMP_MEAN"], "sid") & _ids(wx["HUMIDITY"], "sid")
    keep_df = F.broadcast(spark.createDataFrame([(k,) for k in sorted(keep)], ["sid"]))
    pm = pm.join(keep_df, "sid")
    wx = {v: d.join(keep_df, "sid") for v, d in wx.items()}

    region = (
        pm_raw.filter(F.col(key).isNotNull())
        .groupBy(F.col(key).alias("sid")).agg(F.first("REGION", ignorenulls=True).alias("region"))
    )

    # Complete hourly grid per station, so "1 hour ago" always means exactly 1 hour ago
    bounds = pm.groupBy("sid").agg(F.min("ts").alias("t0"), F.max("ts").alias("t1"))
    grid = bounds.select("sid", F.explode(F.sequence("t0", "t1", F.expr("interval 1 hour"))).alias("ts"))
    df = grid.join(pm.withColumnRenamed("value", "pm25"), ["sid", "ts"], "left")
    for v in cfg.WEATHER_VARS:
        df = df.join(wx[v], ["sid", "ts"], "left")

    w = Window.partitionBy("sid").orderBy("ts")
    roll = lambda n: w.rowsBetween(-(n - 1), 0)

    # Fill weather gaps of up to 3 hours (last known value)
    for v in cfg.WEATHER_VARS:
        df = df.withColumn(v, F.last(v, ignorenulls=True).over(w.rowsBetween(-3, 0)))

    for k in (1, 2, 3, 6, 12):
        df = df.withColumn(f"pm_lag{k}", F.lag("pm25", k).over(w))
    for n in (3, 6, 24):
        df = df.withColumn(f"pm_mean{n}", F.avg("pm25").over(roll(n)))
    for n in (6, 24):
        df = df.withColumn(f"pm_max{n}", F.max("pm25").over(roll(n)))
    df = (
        df.withColumn("temp_d3", F.col("TEMP_MEAN") - F.lag("TEMP_MEAN", 3).over(w))
        .withColumn("hum_d3", F.col("HUMIDITY") - F.lag("HUMIDITY", 3).over(w))
        .withColumn("wspd_d3", F.col("WSPD_SCLR") - F.lag("WSPD_SCLR", 3).over(w))
        .withColumn("wd_sin", F.sin(F.radians("WDIR_VECT")))
        .withColumn("wd_cos", F.cos(F.radians("WDIR_VECT")))
        .withColumn("hour_sin", F.sin(F.hour("ts") * (2 * math.pi / 24)))
        .withColumn("hour_cos", F.cos(F.hour("ts") * (2 * math.pi / 24)))
        .withColumn("month_sin", F.sin((F.month("ts") - 1) * (2 * math.pi / 12)))
        .withColumn("month_cos", F.cos((F.month("ts") - 1) * (2 * math.pi / 12)))
        .withColumn("year", F.year(F.expr("ts - interval 1 minute")))
    )
    for h in cfg.HORIZONS:
        df = df.withColumn(f"pm_future_h{h}", F.lead("pm25", h).over(w))

    needed = (
        ["pm25"] + cfg.WEATHER_VARS
        + [f"pm_lag{k}" for k in (1, 2, 3, 6, 12)]
        + ["temp_d3", "hum_d3", "wspd_d3"]
    )
    feat = df.dropna(subset=needed).join(F.broadcast(region), "sid", "left")
    stages = {"key": key, "key_report": key_report, "stations_kept": len(keep),
              "pm_clean": pm, "grid_joined": df, "features": feat}
    return feat, stages


PM_FEATS = ["pm25", "pm_lag1", "pm_lag2", "pm_lag3", "pm_lag6", "pm_lag12",
            "pm_mean3", "pm_mean6", "pm_mean24", "pm_max6", "pm_max24",
            "hour_sin", "hour_cos", "month_sin", "month_cos"]
WX_FEATS = ["TEMP_MEAN", "HUMIDITY", "WSPD_SCLR", "wd_sin", "wd_cos",
            "temp_d3", "hum_d3", "wspd_d3"]
