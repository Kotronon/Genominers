"""Run the nested Phase 4.4 optimization and evaluation suite."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from genominers.catboost_phase44 import run_catboost_phase44


if __name__ == "__main__":
    run_catboost_phase44()
