"""Central place for file locations. Paths can be overridden with env vars (used by tests)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "static"
DATASET_PATH = ROOT / "data" / "symptoms.csv"
LABEL_COLUMN = "condition"
TOP_K = 5
MAX_SYMPTOMS = 20
MAX_SYMPTOM_LENGTH = 50

# Exact messages required by the brief.
MSG_NO_SYMPTOMS = "Please enter at least one symptom"
MSG_CANNOT_PREDICT = "Unable to predict conditions at this time"


def model_path() -> Path:
    return Path(os.environ.get("HEALTHTRACK_MODEL_PATH", ROOT / "model" / "model.joblib"))


def db_path() -> Path:
    return Path(os.environ.get("HEALTHTRACK_DB_PATH", ROOT / "data" / "healthtrack.db"))
