"""Settings shared by all scripts. Change values here (or with environment variables)."""
import os
from pathlib import Path

# Where the yearly folders (2020, 2021, ...) are. Each folder holds PM25.csv, TEMP_MEAN.csv, etc.
# Tip: use a path WITHOUT spaces (Spark on Windows can be fussy about them).
DATA_DIR = Path(os.environ.get("PM25_DATA_DIR", "data"))
OUT_DIR = Path(os.environ.get("PM25_OUT_DIR", "outputs"))
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"

YEARS = [int(y) for y in os.environ.get("PM25_YEARS", "2020,2021,2022,2023,2024").split(",")]
WEATHER_VARS = ["TEMP_MEAN", "HUMIDITY", "WSPD_SCLR", "WDIR_VECT"]

# Prediction task
HORIZONS = [1, 3, 6]          # hours ahead stored in the feature table
HORIZON = 3                   # main research question
THRESHOLD = float(os.environ.get("PM25_THRESHOLD", "25"))   # ug/m3, "high PM2.5"

# Chronological split (never shuffled)
TRAIN_YEARS = [2020, 2021]
VAL_YEARS = [2022]
TEST_YEARS = [2023, 2024]

# Spark
DRIVER_MEMORY = os.environ.get("SPARK_DRIVER_MEMORY", "4g")
SHUFFLE_PARTITIONS = int(os.environ.get("SPARK_SHUFFLE_PARTITIONS", "16"))

# Model
SEED = 42
N_SEEDS = int(os.environ.get("PM25_SEEDS", "3"))
MAX_EPOCHS = int(os.environ.get("PM25_EPOCHS", "25"))

for d in (OUT_DIR, FIG_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)
