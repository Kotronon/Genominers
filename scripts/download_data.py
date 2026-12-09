"""Download the Precursor Genome ledger (one JSON file, about 30 MB).

Source: https://github.com/lauren-walters/precursor-genome (CC BY 4.0)
Walters et al., arXiv:2607.09903 (2026).

Usage:
    python scripts/download_data.py
"""
from pathlib import Path
from urllib.request import urlretrieve

URL = ("https://raw.githubusercontent.com/lauren-walters/precursor-genome/"
       "main/ledger_precursor_genome.json")
TARGET = Path(__file__).resolve().parents[1] / "data" / "raw" / "ledger_precursor_genome.json"


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        print(f"Already there: {TARGET}")
        return
    print(f"Downloading {URL}")
    urlretrieve(URL, TARGET)
    print(f"Saved to {TARGET} ({TARGET.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
