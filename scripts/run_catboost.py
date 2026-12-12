"""Run the fixed Phase 4.1 CatBoost LOPO comparison."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from genominers.catboost_experiments import run_catboost_suite


def main() -> None:
    run_catboost_suite()


if __name__ == "__main__":
    main()
