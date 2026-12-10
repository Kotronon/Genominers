"""Reproduce and save the unchanged baseline configuration for both targets."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from genominers.experiments import run_suite


def main() -> None:
    run_suite("baselines")


if __name__ == "__main__":
    main()
