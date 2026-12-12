"""Run Phase 4.2 staged CatBoost feature encoding experiments."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from genominers.catboost_encoding import run_catboost_encoding


def main() -> None:
    run_catboost_encoding()


if __name__ == "__main__":
    main()
