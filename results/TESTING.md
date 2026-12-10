# Validation record

Environment: `cait` (Python 3.13.9, scikit-learn 1.6.1, pandas 2.3.1, matplotlib 3.9.4, mendeleev 1.0.0, pytest 8.4.1).

- `conda run -n cait python -m pytest -q`: 29 passed.
- `conda run -n cait python scripts/audit_data.py`: passed; 1,035 original, 956 filtered, 46 precursors/folds, 237 and 135 positives, zero missing numerical feature values, 755 exact source-temperature-rule matches.
- `conda run -n cait python scripts/run_baselines.py`: passed all eight legacy pooled ROC-AUC checks (to three decimals) and all extended metrics matched the saved original-runtime checkpoint within 1e-12.
- `conda run -n cait python scripts/run_ablation.py`: generated all 24 target/feature-set evaluations with 1,104 folds, both aggregation views and all requested figures. The conda wrapper did not return after generating complete artifacts and was interrupted, so its shell exit status is not a clean success.
- Structure checks: both `config.json` files parse; the baseline suite contains 16 metric rows, 368 fold rows and 22,944 prediction rows. The ablation suite contains 48 metric rows, 1,104 fold rows and 68,832 prediction rows. Counts include both aggregation types; every reaction contributes two fold predictions. The full-feature RF pooled predictions exactly match the preserved baseline.

## Remaining issues

The exact generation provenance of the ledger's single DFT-energy scalar is not supplied in the published repository. Published methods describe Materials Project DFT target-reaction calculations, but do not identify the scalar's temperature or exact balanced reaction. This feature remains diagnostic and is excluded from the conservative prospective subset pending verification. The local historical version of mendeleev is unknown; the precursor table is hash-pinned in the configs. The element-out splitter's `elements` values omit O, H, C and N, so that splitter does not hold out every constituent element; this task reports LOPO only. Recorded heating conditions are treated as planned inputs without independent timestamp verification. No independent re-adjudication of XRD labels, refinement-quality sensitivity analysis, calibration, or external validation was performed. The source temperature rule matches only 755 of 956 observed temperatures; differences were preserved.
