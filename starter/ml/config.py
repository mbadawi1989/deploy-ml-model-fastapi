"""Shared constants and paths. Paths are resolved from this file so the code
works the same locally, in CI and on the hosting platform."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "census.csv"
MODEL_DIR = PROJECT_ROOT / "model"
MODEL_PATH = MODEL_DIR / "model.joblib"
ENCODER_PATH = MODEL_DIR / "encoder.joblib"
LB_PATH = MODEL_DIR / "lb.joblib"
SLICE_OUTPUT_PATH = PROJECT_ROOT / "slice_output.txt"

LABEL = "salary"
CAT_FEATURES = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]
