"""Project-wide paths and constants (resolved relative to the repo root, not the CWD)."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
 
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "REAL_CycPeptMPDB.csv"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
 
SMILES_COL = "SMILES"
TARGET_COL = "PAMPA"
 
RANDOM_SEED = 42
