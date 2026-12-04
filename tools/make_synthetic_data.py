"""Creates FAKE data with the same file layout as the BC yearly CSVs, so the code can be tested
without the real files. Do NOT use this for the report. Usage: python tools/make_synthetic_data.py data_fake"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data_fake")
rng = np.random.default_rng(1)
YEARS = range(2020, 2025)
stations = [(f"E{i:07d}", f"Station_{i}", ["02 - Lower Mainland", "03 - Thompson Okanagan", "06 - Northeast"][i % 3])
            for i in range(1, 9)]
no_weather = {"E0000007", "E0000008"}           # these two have PM2.5 only
cols = ["DATE_PST", "DATE", "TIME", "STATION_NAME", "STATION_NAME_FULL", "EMS_ID", "NAPS_ID",
        "RAW_VALUE", "ROUNDED_VALUE", "UNIT", "INSTRUMENT", "PARAMETER", "OWNER", "REGION"]
smoke_years = {2020: 0.4, 2021: 1.0, 2022: 0.5, 2023: 1.6, 2024: 0.7}


def ar1(n, phi, sigma):
    e = rng.normal(0, sigma, n); x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def rows(ems, name, region, ts, vals, param, unit, instr):
    d = pd.DataFrame({"DATE_PST": ts.strftime("%Y-%m-%d %H:%M"), "DATE": ts.strftime("%Y-%m-%d"),
                      "TIME": ts.strftime("%H:%M"), "STATION_NAME": name, "STATION_NAME_FULL": name + "_full",
                      "EMS_ID": ems, "NAPS_ID": 100000, "RAW_VALUE": vals,
                      "ROUNDED_VALUE": np.round(vals, 1), "UNIT": unit, "INSTRUMENT": instr,
                      "PARAMETER": param, "OWNER": "TEST", "REGION": region})
    return d[cols]


for y in YEARS:
    ts = pd.date_range(f"{y}-01-01 01:00", f"{y + 1}-01-01 00:00", freq="h")
    n = len(ts); doy = ts.dayofyear.values; hr = ts.hour.values
    temp_base = 8 - 12 * np.cos(2 * np.pi * (doy - 20) / 365) + 4 * np.sin(2 * np.pi * (hr - 9) / 24)
    # province-wide smoke episodes in summer, stronger in bad years
    smoke = np.zeros(n)
    for _ in range(int(6 * smoke_years[y]) + 1):
        start = rng.integers(180 * 24, 260 * 24); length = rng.integers(24, 150)
        smoke[start:start + length] += rng.uniform(20, 120) * smoke_years[y]
    ft = {v: [] for v in ["PM25", "TEMP_MEAN", "HUMIDITY", "WSPD_SCLR", "WDIR_VECT"]}
    for ems, name, region in stations:
        temp = temp_base + ar1(n, 0.95, 0.5)
        hum = np.clip(75 - 1.6 * (temp - 5) + ar1(n, 0.9, 2), 5, 100)
        wspd = np.abs(2 + ar1(n, 0.9, 0.6)); wdir = (180 + 60 * ar1(n, 0.97, 0.3)) % 360
        base = np.exp(1.5 + ar1(n, 0.97, 0.12)) * (1 + 0.3 * (hr > 16))
        pm = base + smoke * rng.uniform(0.7, 1.2) * (1 + 0.01 * np.clip(temp - 15, 0, None)) + rng.normal(0, 1, n)
        pm[rng.random(n) < 0.03] = np.nan                       # missing readings
        pm[rng.random(n) < 0.002] = -0.4                        # instrument noise
        d = rows(ems, name, region, ts, pm, "PM25", "ug/m3", "BAM")
        ft["PM25"].append(pd.concat([d, d.sample(frac=0.005, random_state=1)]))  # a few duplicates
        if ems not in no_weather:
            for v, arr, unit in [("TEMP_MEAN", temp, "degC"), ("HUMIDITY", hum, "%"),
                                 ("WSPD_SCLR", wspd, "km/h"), ("WDIR_VECT", wdir, "deg")]:
                a = arr.copy(); a[rng.random(n) < 0.04] = np.nan
                ft[v].append(rows(ems, name, region, ts, a, v, unit, "MET"))
    (out / str(y)).mkdir(parents=True, exist_ok=True)
    for v, parts in ft.items():
        pd.concat(parts).to_csv(out / str(y) / f"{v}.csv", index=False)
print("wrote", out)
