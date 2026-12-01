# Genominers

## Daten aus den ZIP-Dateien entpacken

Beide Archive müssen vom **Stammverzeichnis des Repositories** aus entpackt werden. Dadurch entstehen bzw. werden aktualisiert:

- `data/`
- `precursor-genome/`

Damit alle denselben Datenstand erhalten, löscht der folgende Ablauf zuerst die bestehenden Zielordner und entpackt die ZIP-Dateien anschließend neu.

### macOS / Linux

```bash
cd /Pfad/zum/Repository/Genominers

rm -rf data precursor-genome __MACOSX
unzip -q data.zip -d .
unzip -q precursor-genome.zip -d .
```

Der letzte Schritt entfernt die macOS-Metadaten, falls sie erzeugt wurden:

```bash
rm -rf __MACOSX
```

### Windows (PowerShell)

```powershell
cd C:\Pfad\zum\Repository\Genominers

Remove-Item -Recurse -Force data, precursor-genome, __MACOSX -ErrorAction SilentlyContinue
Expand-Archive -Force data.zip .
Expand-Archive -Force precursor-genome.zip .
```

## Erwartete Ordnerstruktur

Nach dem Entpacken sollten mindestens diese Pfade vorhanden sein:

```text
Genominers/
├── data/
├── precursor-genome/
├── data.zip
└── precursor-genome.zip
```

---

## Code (foundation for the consultation on 7 December)

The pipeline covers the four foundation steps from the kick-off plan. It loads the
dataset directly from the public Precursor Genome repository, so no ZIP or LFS is needed.

### Setup

```bash
pip install -r requirements.txt
pip install -e .
python scripts/download_data.py      # ledger JSON (~30 MB) into data/raw/
pytest -q                            # checks: 956 reactions, no leakage, order independence
python scripts/run_baselines.py      # baselines + one example model, ~30 s
```

### Files

| File | Step | What it does |
|---|---|---|
| `src/genominers/data.py` | 1 · Data | Ledger → one row per reaction; filtering 1,035 → 956 (26 physical failures, 53 without temperature); target `y` = both precursors in one new compound (237 positives, 25%); hold time |
| `tables/precursors.csv` | 2 · Features | One row per precursor: cation, oxidation state, compound type (hand-curated), melting point (ledger), element properties (mendeleev). Rebuild with `scripts/build_precursor_table.py` |
| `src/genominers/features.py` | 2 · Features | Feature table, one row per reaction. Pair combined independent of order (smaller and larger value of each property), compound-type counts, plus temperature, hold time, reaction energy. `feature_sets()` gives the input sets for the comparison: energy → + conditions → + chemistry |
| `src/genominers/splits.py` | 3 · Split | Leave one precursor out (46 folds) and leave one element out, as index generators, no copies of the data |
| `src/genominers/evaluate.py` | 4 · Evaluation | `evaluate()` trains a model on every fold and reports ROC-AUC and balanced accuracy, pooled and per fold; baselines always "no" and one-feature logistic regression |
| `scripts/run_baselines.py` | | Runs everything end to end |
| `tests/test_pipeline.py` | | Checks the numbers from the kick-off and that no test precursor leaks into training |

### Plugging in a model

```python
from catboost import CatBoostClassifier
from genominers.data import load_dataset
from genominers.features import build_features, feature_sets
from genominers.splits import leave_one_precursor_out
from genominers.evaluate import evaluate

df = load_dataset()
X = build_features(df)
cols = feature_sets(X, categorical=True)["energy + conditions + chemistry"]
result = evaluate(
    lambda: CatBoostClassifier(auto_class_weights="Balanced",
                               cat_features=["compound_pair"], verbose=0),
    X[cols], df["y"], leave_one_precursor_out(df))
print(result["pooled"])          # metrics over all test predictions
result["per_fold"]               # one row per held-out precursor
```

### First numbers (leave one precursor out)

| Model | ROC-AUC | Balanced accuracy |
|---|---|---|
| Always "no" | 0.50 | 0.50 |
| Reaction energy only | 0.56 | 0.55 |
| Temperature only | 0.69 | 0.68 |
| Example: random forest, all inputs | 0.85 | 0.76 |

Each reaction involves two precursors, so it is tested in two folds; pooled metrics count it twice.

Data: Walters et al., *The Precursor Genome*, arXiv:2607.09903 (2026), CC BY 4.0.
