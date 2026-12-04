# %% [markdown]
# # 03. Performance experiment
# Same Spark pipeline timed on 1, 3 and 5 years of data, with 1 core and with all cores,
# plus a plain pandas version of a simpler step (PM2.5 only) for comparison.

# %%
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from pipeline import get_spark, build_features

N_CORES = os.cpu_count()
SIZES = [n for n in (1, 3, 5) if n <= len(cfg.YEARS)]
REPEATS = int(os.environ.get("PM25_PERF_REPEATS", "2"))
print("cores on this machine:", N_CORES, "| sizes (years):", SIZES, "| repeats:", REPEATS)

# %% [markdown]
# ## Spark runs (a new Spark session per core setting; the timed action is the full feature build + count)

# %%
rows = []
for label, master in (("1 core", "local[1]"), (f"all cores ({N_CORES})", "local[*]")):
    spark = get_spark(master, app=f"perf-{label}")
    build_features(spark, cfg.YEARS[:1])[0].count()          # warm-up (JVM, file cache), not timed
    for n in SIZES:
        years = cfg.YEARS[:n]
        for r in range(REPEATS):
            t0 = time.time()
            feat, _ = build_features(spark, years)
            cnt = feat.count()
            dt = time.time() - t0
            rows.append({"engine": f"Spark, {label}", "years": n, "run": r, "seconds": dt, "rows_out": cnt})
            print(f"Spark {label:>16} | {n} yr | run {r} | {dt:6.1f}s | {cnt:,} rows")
    spark.stop()

# %% [markdown]
# ## pandas comparison (PM2.5 only: load, clean, lags, rolling mean). No weather join, so it is a lighter job than the Spark one.

# %%
def pandas_job(years):
    d = pd.concat([pd.read_csv(cfg.DATA_DIR / str(y) / "PM25.csv", usecols=["DATE_PST", "EMS_ID", "RAW_VALUE"])
                   for y in years])
    d = d.dropna(subset=["RAW_VALUE"]).copy()
    d["RAW_VALUE"] = d["RAW_VALUE"].clip(lower=0)
    d = d.groupby(["EMS_ID", "DATE_PST"], as_index=False)["RAW_VALUE"].mean().sort_values(["EMS_ID", "DATE_PST"])
    g = d.groupby("EMS_ID")["RAW_VALUE"]
    for k in (1, 3, 6, 12):
        d[f"lag{k}"] = g.shift(k)
    d["mean24"] = g.transform(lambda s: s.rolling(24, min_periods=1).mean())
    return len(d)

for n in SIZES:
    for r in range(REPEATS):
        t0 = time.time()
        try:
            cnt = pandas_job(cfg.YEARS[:n]); dt = time.time() - t0
        except MemoryError:
            cnt, dt = -1, float("nan")
        rows.append({"engine": "pandas (PM2.5 only)", "years": n, "run": r, "seconds": dt, "rows_out": cnt})
        print(f"pandas | {n} yr | run {r} | {dt:6.1f}s")

# %%
res = pd.DataFrame(rows); res.to_csv(cfg.TAB_DIR / "performance_all_runs.csv", index=False)
tab = res.groupby(["engine", "years"])["seconds"].mean().unstack("years").round(1)
print(tab.to_string())
tab.to_csv(cfg.TAB_DIR / "performance_summary.csv")

one = [c for c in tab.index if c.endswith("1 core")][0]
allc = [c for c in tab.index if "all cores" in c][0]
speed = (tab.loc[one] / tab.loc[allc]).round(2)
print("\nSpeed-up of all cores vs 1 core:", speed.to_dict())
growth = (tab.loc[allc] / tab.loc[allc].iloc[0]).round(2)
print("Run time relative to 1 year (all cores):", growth.to_dict())

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for e, r_ in tab.iterrows():
    ax[0].plot(r_.index, r_.values, marker="o", label=e)
ax[0].set_xticks(SIZES); ax[0].set_xlabel("Years of data"); ax[0].set_ylabel("Seconds")
ax[0].set_title("Run time vs data size"); ax[0].legend(fontsize=8)
ax[1].bar([str(s) for s in speed.index], speed.values, color="#4c78a8")
ax[1].axhline(1, color="grey", ls="--"); ax[1].set_xlabel("Years of data")
ax[1].set_ylabel("Speed-up (1 core time / all cores time)"); ax[1].set_title("Effect of using all cores")
plt.tight_layout(); plt.savefig(cfg.FIG_DIR / "fig4_performance.png", dpi=160); plt.show()
