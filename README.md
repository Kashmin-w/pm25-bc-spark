# Predicting high PM2.5 in British Columbia with PySpark and PyTorch

Big Data Analytics term project, Deliverable 2. Fairleigh Dickinson University, Vancouver.
Team: Kashmin Wijayasekara, Dushyant Sabharwal.

**Question.** Using the BC Air Quality verified hourly data (2020 to 2024), can we predict whether PM2.5
will be at or above 25 µg/m³ three hours from now, and do we do better than just assuming "same as now" (persistence)?
Does adding weather help? How does the Spark pipeline scale?

## What the code does

| Step | File | What happens |
|---|---|---|
| 1 | `01_data_prep_spark.py` | Spark loads PM2.5 and weather CSVs, checks quality (missing, negative, duplicates), cleans, joins on station + hour, builds lag and rolling window features, makes the EDA chart, writes `features.parquet` |
| 2 | `02_train_model.py` | Chronological split (train 2020-21, validate 2022, test 2023-24). Compares persistence, logistic regression, a PyTorch MLP without weather and with weather. Precision, recall, F1, PR-AUC, confusion matrices, 3 seeds |
| 3 | `03_performance_spark.py` | Times the Spark pipeline on 1, 3 and 5 years with 1 core vs all cores, plus a pandas version of a lighter job |

Spark operations used: load, filter, groupBy aggregation, joins (station + hour, broadcast join for the station list),
window functions (lag, lead, rolling mean and max, last-known-value fill), explode/sequence for a complete hourly grid, Parquet output.

`pipeline.py` holds the shared Spark code, `config.py` holds the settings (years, threshold, split, memory).

## Setup (Windows)

1. Install **Java 17 or 21** (for example Temurin 21) and **Python 3.10 or newer**. We ran the project on Java 21.0.13 and Python 3.14. Check with `java -version` and `python --version`.
2. Put the data in this folder so it looks like this (copy your yearly folders; only the five files below are used):
   ```
   data\2020\PM25.csv, TEMP_MEAN.csv, HUMIDITY.csv, WSPD_SCLR.csv, WDIR_VECT.csv
   data\2021\...   data\2022\...   data\2023\...   data\2024\...
   ```
   If the data is somewhere else, set `PM25_DATA_DIR` instead (use a path without spaces, e.g. `C:\bigdata\`).
3. Open a terminal in this folder and run:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   If `pip install torch` is very slow, the CPU build is enough: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Run

```
python run_all.py
```
or one at a time (`python 01_data_prep_spark.py`, then 02, then 03). Notebook versions are in `notebooks/`
(same code, run them from the repo root folder, or just use the .py files).

Low on memory? Set `SPARK_DRIVER_MEMORY=3g` before running. To test quickly on less data: `PM25_YEARS=2022,2023,2024` (then adjust the split in `config.py`).
Spark prints a few harmless warnings on Windows (winutils, native-hadoop). If the Parquet write fails, the script falls back to pandas automatically.

## Output files explained

### Tables (`outputs/tables/`)

| File | What it shows |
|---|---|
| `data_quality.csv` | Raw PM2.5 row and station counts, date range, missing and negative readings, and duplicate station-hours. |
| `row_retention.csv` | Clean station-hours, the complete hourly grid and usable feature rows, each as a share of the grid (Table 1). |
| `threshold_balance.csv` | Percentage of clean station-hours each year at or above 10, 15, 25 and 35 µg/m³. |
| `high_share_by_region_year.csv` | Percentage of modelling rows with high PM2.5 and the number of stations in each region and year. |
| `split_summary.csv` | Years, row counts and percentage of high targets in each split after dropping rows without a reading three hours ahead. |
| `results_all_runs.csv` | Test metrics and confusion counts for each baseline and each MLP seed, for 2023 alone and 2023–2024 together. |
| `results_summary.csv` | Use the `test 2023-2024` rows for Table 3. Each MLP row averages three seeds. |
| `performance_all_runs.csv` | Elapsed seconds and output rows for each timed run, by engine and number of years. |
| `performance_summary.csv` | Mean seconds for 1, 3 and 5 years (Table 4). Divide one-core Spark time by all-core Spark time to get the speed-up. |

### Figures (`outputs/figures/`)

| File | What it shows |
|---|---|
| `fig1_eda.png` | Monthly mean PM2.5 by year and the share of high hours in five regions. |
| `fig2_model_comparison.png` | Precision–recall curves and bars comparing precision, recall and F1 on the 2023–2024 test set. |
| `fig3_confusion.png` | Confusion matrices for persistence and the MLP with weather. |
| `fig4_performance.png` | Run times and Spark speed-up (Figure 3 in the report). The pandas job skips the weather join. |

`outputs/results.json` records the forecast horizon, threshold, split years, seed count and model summary.

## Notes and limits

* Weather and PM2.5 may use different station IDs; the code picks the join key (EMS_ID or station name) with more matching stations and prints the coverage.
* Only stations with PM2.5, temperature and humidity are kept. Weather gaps of up to 3 hours are filled with the last value; longer gaps drop the row.
* The test set includes 2023, an extreme wildfire smoke season, so it is deliberately harder than the training years.
* `tools/make_synthetic_data.py` builds fake data to test the code. It is only for testing; do not use it for results.
