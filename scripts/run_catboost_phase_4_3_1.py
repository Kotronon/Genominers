"""Run the Phase 4.3.1 optimization audit and recovery suite."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from genominers.catboost_phase431 import run_catboost_phase431


if __name__ == "__main__":
    run_catboost_phase431()
