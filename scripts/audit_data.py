"""Write the read-only methodological audit and supporting tables."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from genominers.audit import FEATURE_PROVENANCE, audit_dataset
from genominers.data import load_ledger
from genominers.features import load_precursor_table


def audit() -> None:
    result = audit_dataset(load_ledger(), load_precursor_table())
    out = ROOT / "results" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    names = {"categories": "categories", "relationship": "temperature_vs_melting",
             "precursor_consistency": "precursor_consistency", "quality": "active_refinement_quality",
             "missing": "missing_features", "ranges": "feature_ranges"}
    for key, filename in names.items():
        result[key].to_csv(out / f"{filename}.csv", index=False)
    (out / "summary.json").write_text(json.dumps(result["summary"], indent=2) + "\n")
    (out / "feature_provenance.json").write_text(json.dumps({
        key: {"source": value[0], "unit": value[1], "definition": value[2]}
        for key, value in FEATURE_PROVENANCE.items()}, indent=2) + "\n")
    summary, quality = result["summary"], result["quality"]
    rows = result["categories"].to_markdown(index=False) if False else result["categories"].to_csv(index=False)
    source = "https://arxiv.org/html/2607.09903v1"
    text = f"""# Methodological audit

The frozen population contains {summary['original']} original reactions, {summary['filtered']} filtered reactions, 46 precursors and 46 LOPO folds. Filtering removes 26 physical failures and 53 further records without a heating temperature. No data values, category assignments or labels were changed. There are 237 joint-compound positives and 135 complete-only positives. See `categories.csv` for every category and both explicit label mappings. Raw unclassified physical failures are excluded before labeling.

## Feature definitions and units

`feature_provenance.json` documents every input family and `feature_ranges.csv` gives observed numerical ranges. The 25 numeric inputs comprise one energy, two conditions and 22 chemistry features (two independently sorted values for each of eight numerical properties and six compound-type counts). The sorted `compound_pair` text field is available in the existing pipeline but is excluded from all experiments here. Independently sorting properties preserves pair order invariance but loses which properties belong to the same precursor. These descriptors are a compact representative-element encoding, not full formula compositions.

The precursor table is frozen. Its script obtains elemental properties from mendeleev and manually specifies representative element, oxidation state and chemical family. P is the representative element for ammonium phosphates, K for KH2PO4; this is a modeling convention, not a universal definition of cation. Mixed-valence Co3O4, Fe3O4 and Mn3O4 use 2.667. The `elements` column lists selected nonvolatile elements rather than every formula element; it is not a model feature. Therefore the optional existing element-out splitter is not a strict holdout of all chemical elements (O, H, C and N are omitted). No element-out result is used here. The exact historical mendeleev version was not recorded; the committed CSV, its hash and current environment are retained for reproducibility. Atomic weights and oxidation states are rounded to three decimals by the existing build script.

All 46 formula identifiers and CAS numbers are internally consistent across the ledger, and each ledger melting-point value matches the frozen table exactly. There are {summary['missing_feature_values']} missing feature values and no non-finite numeric inputs. No imputation was performed. Reversed pairs and changed labels/categories produce exactly identical features. There are no duplicate unordered precursor pairs. Hold times are 60 minutes in 750 samples and 240 minutes in 206 samples, preserved as recorded. The source protocol describes a nominal one-hour dwell; it does not justify changing the four-hour records.

## Category meaning

Unreacted means original precursor phases remain; transformed means conversion without the target; partially reacted means target plus residual precursors; completely reacted means target without detectable residual precursors. Both targets label transformed and unreacted as zero. Joint-compound additionally labels partially reacted positive. These are expert XRD category labels, not quantitative reaction yields. Their chemical assignments cannot be independently re-adjudicated from category strings alone. [Source definitions]({source}#S3).

## Energy provenance and leakage

The paper describes Materials Project DFT target-reaction thermodynamics, supporting a pre-experiment interpretation. The released code does not establish which temperature or balanced reaction produced the single ledger scalar. Independence of that exact scalar remains unverified; no outcome dependence was demonstrated. Energy-containing runs remain diagnostic and are excluded from the conservative prospective subset pending verification. [Methods]({source}#S2.SS4); full evidence and resolution requirements are in `../../scripts/docs/dft_provenance.json`.

Only an explicit feature allowlist enters estimators. Sample IDs, category strings, physical failures, products, XRD phases, refinement scores, masses recovered and SEM/EDS are excluded. Fitting and scaling occur within training folds. Perturbing labels verifies code-path separation, but cannot prove upstream DFT provenance. Population filtering conditions on successful handling and recorded temperature; performance applies to that selected population, not all attempted syntheses. Recorded conditions are valid prospective inputs only when the corresponding planned values are available before synthesis; their equivalence is assumed, not timestamp-verified.

## Heating and melting points

The source schedules temperatures using a clipped, rounded two-thirds rule on the lower melting/decomposition value in Celsius. Some entries are decomposition proxies. [Experimental protocol]({source}#S2.SS2). The rule is a source-specific schedule, not a Kelvin-based physical derivation. Applying the published expression literally matches {summary['rule_exact_matches']} of 956 recorded temperatures; {956-summary['rule_exact_matches']} differ and are retained. The Pearson correlation with the lower melting point is {summary['temperature_min_mp_pearson']:.6f}; Spearman is {summary['temperature_min_mp_spearman']:.6f}. `temperature_vs_melting.csv` preserves each residual. The protocol is a likely explanation for substantial redundancy. Removing one variable can leave a proxy in the other, while other chemistry descriptors also encode precursor identity. Predictive ablations do not identify causal effects.

## Label-quality limitations retained for comparability

Only the sample's active scan and that scan's active refinement were inspected. Human-quality counts (including missing) are {quality.human_quality_score.value_counts(dropna=False).to_dict()}; active scan statuses are {quality.active_scan_status.value_counts(dropna=False).to_dict()}. See `active_refinement_quality.csv` for sample IDs. The frozen baseline population is retained, including poor-quality or missing-quality records; no new QC filter or weighting was silently introduced. Quality sensitivity analysis and independent phase reassessment remain unresolved. The local ledger stores category values in XRD outcomes as well as sample outcomes, whereas the newer schema recommends sample-level categories; agreement is checked and conflicts fail explicitly.

## Validation

The executable audit checks counts, all four categories, both label mappings, precursor and CAS consistency, exact melting-point agreement, finite features, pair invariance, outcome-column isolation, LOPO exclusion and twice-per-reaction coverage. Unit checks verify metadata and plausible ranges, not laboratory calibration. The complete test command and final status are recorded in `../TESTING.md`.
"""
    (out / "REPORT.md").write_text(text)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    audit()
