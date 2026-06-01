import os
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = BASE_DIR / "results"

DATA_DIR.mkdir(exist_ok=True, parents=True)
CACHE_DIR.mkdir(exist_ok=True, parents=True)
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

DEFAULT_SYMBOLS = ['KO', 'PEP']
DEFAULT_START = '2015-01-01'
DEFAULT_END = '2025-06-01'
TRAIN_RATIO = 0.7
VAL_RATIO = 0.0
TEST_RATIO = 1 - TRAIN_RATIO - VAL_RATIO

MAX_MISSING_PCT = 0.05
CLEAN_METHOD = 'ffill'  # 'ffill', 'linear', or 'drop'

AUTO_ADJUST = True
INTERVAL = '1d'  # '1d', '1h', '1m', etc.
USE_CACHE = True

ADD_TECHNICALS = False

if __name__ == "__main__":
    print(f"BASE_DIR: {BASE_DIR}")
    print(f"CACHE_DIR: {CACHE_DIR}")
    print(f"DEFAULT_SYMBOLS: {DEFAULT_SYMBOLS}")