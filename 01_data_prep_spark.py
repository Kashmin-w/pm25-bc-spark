# %% [markdown]
# # 01. Data preparation and exploration with Spark
# Loads the BC verified hourly files with PySpark, checks quality, cleans, joins PM2.5 with weather,
# builds window features, makes the EDA chart and saves the feature table for the model.

# %%
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pyspark import StorageLevel
from pyspark.sql import functions as F

import config as cfg
from pipeline import get_spark, read_var, build_features

spark = get_spark()
print("Spark", spark.version, "| years:", cfg.YEARS, "| data dir:", cfg.DATA_DIR)

# %% [markdown]
# ## 1. Load and examine the raw PM2.5 files (Spark operation: load)

# %%
pm_raw = read_var(spark, "PM25", cfg.YEARS)
pm_raw.printSchema()
pm_raw.show(5, truncate=False)

# %% [markdown]
# ## 2. Data quality: missing, negative and duplicate values (Spark operations: filter, groupBy, count)

# %%
n_raw = pm_raw.count()
n_null = pm_raw.filter(F.col("value").isNull()).count()
n_neg = pm_raw.filter(F.col("value") < 0).count()
n_dup = n_raw - pm_raw.dropDuplicates(["ts", "EMS_ID"]).count()
n_st = pm_raw.select("EMS_ID").distinct().count()
t_min, t_max = pm_raw.agg(F.date_format(F.min("ts"), "yyyy-MM-dd HH:mm"), F.date_format(F.max("ts"), "yyyy-MM-dd HH:mm")).first()
quality = pd.DataFrame({
    "check": ["rows (all years)", "stations", "first timestamp", "last timestamp",
              "missing PM2.5 value", "negative PM2.5 value", "duplicate station-hour rows"],
    "value": [n_raw, n_st, str(t_min), str(t_max), n_null, n_neg, n_dup],
    "share_of_rows_%": [None, None, None, None, round(100 * n_null / n_raw, 2),
                        round(100 * n_neg / n_raw, 2), round(100 * n_dup / n_raw, 2)],
})
print(quality.to_string(index=False))
quality.to_csv(cfg.TAB_DIR / "data_quality.csv", index=False)

# %% [markdown]
# ## 3. Clean, join with weather, build features (Spark operations: filter, join, window functions)
# * duplicates averaged to one value per station-hour, tiny negatives set to 0
# * only stations with PM2.5 plus temperature and humidity are kept
# * a complete hourly grid per station is built so lags are exactly N hours back
# * weather gaps of up to 3 hours are filled with the last known value

# %%
t0 = time.time()
feat, st = build_features(spark, cfg.YEARS)
feat = feat.persist(StorageLevel.MEMORY_AND_DISK)
n_feat = feat.count()
print(f"station key used for the join: {st['key']}   (stations matched per key: {st['key_report']})")
print(f"stations kept (PM2.5 + temperature + humidity): {st['stations_kept']}")
print(f"feature rows: {n_feat:,}  (built in {time.time() - t0:.0f}s)")

pm_clean = st["pm_clean"].persist(StorageLevel.MEMORY_AND_DISK)
n_pm = pm_clean.count()
n_grid = st["grid_joined"].count()
retention = pd.DataFrame({
    "stage": ["clean PM2.5 station-hours", "complete hourly grid (kept stations)", "rows usable for modelling"],
    "rows": [n_pm, n_grid, n_feat],
})
retention["share_of_grid_%"] = (100 * retention["rows"] / n_grid).round(1)
print(retention.to_string(index=False))
retention.to_csv(cfg.TAB_DIR / "row_retention.csv", index=False)

# %%
feat.select("sid", "region", "ts", "pm25", "TEMP_MEAN", "HUMIDITY", "WSPD_SCLR",
            "pm_lag1", "pm_mean24", "pm_future_h3").orderBy("sid", "ts").show(8, truncate=False)

# %% [markdown]
# ## 4. Exploratory analysis (Spark groupBy / aggregation, then plot the small result)

# %%
pm_ym = (pm_clean.withColumn("ts_e", F.expr("ts - interval 1 minute")).withColumn("year", F.year("ts_e")).withColumn("month", F.month("ts_e"))
         .groupBy("year", "month")
         .agg(F.avg("value").alias("mean_pm25"), F.max("value").alias("max_pm25"),
              (100 * F.avg((F.col("value") >= cfg.THRESHOLD).cast("double"))).alias("pct_high"))
         .orderBy("year", "month").toPandas())
print(pm_ym.sort_values("mean_pm25", ascending=False).head(6).to_string(index=False))

# share of hours above several candidate thresholds (used to choose the "high" threshold)
bal = pm_clean.withColumn("year", F.year(F.expr("ts - interval 1 minute"))).groupBy("year").agg(
    *[(100 * F.avg((F.col("value") >= t).cast("double"))).alias(f">= {t} ug/m3") for t in (10, 15, 25, 35)]
).orderBy("year").toPandas().round(2)
print("\nPercent of station-hours at or above each threshold:\n", bal.to_string(index=False))
bal.to_csv(cfg.TAB_DIR / "threshold_balance.csv", index=False)

reg = (feat.groupBy("region", "year")
       .agg((100 * F.avg((F.col("pm25") >= cfg.THRESHOLD).cast("double"))).alias("pct_high"),
            F.countDistinct("sid").alias("stations"))
       .orderBy("region", "year").toPandas())
reg.to_csv(cfg.TAB_DIR / "high_share_by_region_year.csv", index=False)
print("\nHigh-PM2.5 share by region and year (modelling rows):\n", reg.round(2).to_string(index=False))

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for y, g in pm_ym.groupby("year"):
    ax[0].plot(g["month"], g["mean_pm25"], marker="o", label=str(int(y)))
ax[0].set_xticks(range(1, 13)); ax[0].set_xlabel("Month"); ax[0].set_ylabel("Mean PM2.5 (µg/m³)")
ax[0].set_title("Monthly mean PM2.5 by year (all stations)"); ax[0].legend(title="Year")
top = reg.groupby("region")["stations"].max().sort_values(ascending=False).head(5).index
for r_, g in reg[reg["region"].isin(top)].groupby("region"):
    ax[1].plot(g["year"], g["pct_high"], marker="o", label=str(r_)[:24])
ax[1].set_xticks(sorted(reg["year"].unique())); ax[1].set_xlabel("Year")
ax[1].set_ylabel(f"% of hours with PM2.5 ≥ {cfg.THRESHOLD:g} µg/m³")
ax[1].set_title("Share of high-PM2.5 hours by region"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(cfg.FIG_DIR / "fig1_eda.png", dpi=160); plt.show()

peak = pm_ym.loc[pm_ym["mean_pm25"].idxmax()]
print(f"Observation: highest monthly mean PM2.5 is {peak['mean_pm25']:.1f} µg/m³ in "
      f"{int(peak['year'])}-{int(peak['month']):02d}; summer months (Jul to Sep) drive the high hours.")

# %% [markdown]
# ## 5. Save the feature table for the model
# Spark writes Parquet. On Windows this needs Hadoop's winutils; if it fails we fall back to
# collecting the (small, float32) feature table and writing it with pandas.

# %%
cols = (["sid", "region", "ts", "year"] + [f"pm_future_h{h}" for h in cfg.HORIZONS]
        + ["pm25", "pm_lag1", "pm_lag2", "pm_lag3", "pm_lag6", "pm_lag12", "pm_mean3", "pm_mean6",
           "pm_mean24", "pm_max6", "pm_max24", "TEMP_MEAN", "HUMIDITY", "WSPD_SCLR", "wd_sin", "wd_cos",
           "temp_d3", "hum_d3", "wspd_d3", "hour_sin", "hour_cos", "month_sin", "month_cos"])
out = cfg.OUT_DIR / "features.parquet"
out_df = feat.select(*cols)
try:
    if os.environ.get("PM25_FORCE_PANDAS_EXPORT"):
        raise RuntimeError("forced pandas export")
    out_df.write.mode("overwrite").parquet(str(out))
    print("Spark wrote", out)
except Exception as e:
    print("Spark parquet write failed (", str(e)[:80], ") -> using pandas fallback")
    import shutil
    if out.is_dir():
        shutil.rmtree(out)
    pdf = out_df.toPandas()
    for c in pdf.columns:
        if str(pdf[c].dtype) == "float64":
            pdf[c] = pdf[c].astype("float32")
    pdf.to_parquet(out, index=False)
    print("pandas wrote", out, pdf.shape)

# %%
spark.stop()
