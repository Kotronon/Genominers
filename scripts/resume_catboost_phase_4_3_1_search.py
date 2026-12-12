"""Resume Phase 4.3.1 from the completed validation audit through D and E."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from genominers.catboost_phase431 import resume_catboost_phase431_search


if __name__ == "__main__":
    resume_catboost_phase431_search()
