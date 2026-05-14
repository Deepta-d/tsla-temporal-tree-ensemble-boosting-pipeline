"""Pipeline configuration: paths, splits, random seed."""

from pathlib import Path

# Default TSLA CSV (override with env TSLA_CSV or CLI if you extend train.py)
DATA_PATH = Path(r"c:\Users\DELL\Downloads\TSLA.csv")

# Chronological fractions: train, validation, test (must sum to <= 1.0; test = remainder)
TRAIN_FRAC = 0.65
VAL_FRAC = 0.15
# test = 1 - TRAIN_FRAC - VAL_FRAC

RANDOM_STATE = 42

# Hyperparameter search
N_ITER_SEARCH = 25
CV_SPLITS = 5
N_JOBS = -1

# Output artifacts
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
