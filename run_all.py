"""Runs the three scripts in order. Usage: python run_all.py"""
import subprocess, sys
for s in ("01_data_prep_spark.py", "02_train_model.py", "03_performance_spark.py"):
    print(f"\n===== {s} =====", flush=True)
    if subprocess.call([sys.executable, s]) != 0:
        sys.exit(f"{s} failed, see the message above")
print("\nDone. Results are in the outputs folder.")
