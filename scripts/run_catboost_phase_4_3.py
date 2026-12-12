"""Run the nested Phase 4.3 CatBoost feature/model selection suite."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from genominers.catboost_phase43 import run_phase43


def main() -> None:
    run_phase43()


if __name__ == "__main__":
    main()
