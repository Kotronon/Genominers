"""Build tables/precursors.csv: one row per precursor (46) with its properties.

Hand-curated per precursor (checked by charge balance):
  cation       the element that carries the reactivity (for the ammonium
               phosphates this is P; for KH2PO4 it is K, with P as a
               second element)
  ox_state     oxidation state of the cation (mixed-valence oxides such as
               Fe3O4 get the average, e.g. 8/3)
  compound     oxide, peroxide, carbonate, hydroxide, phosphate or oxalate

From the ledger: melting point (deg C), as used for Tammann's rule.
From mendeleev (cation): Pauling electronegativity, atomic radius (pm),
atomic number, atomic weight, group, period.

Usage:
    python scripts/build_precursor_table.py
"""
from pathlib import Path
import sys

import pandas as pd
from mendeleev import element
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from genominers.data import load_ledger  # noqa: E402

# formula: (cation, other key elements, oxidation state of cation, compound type)
CURATED = {
    "(NH4)2HPO4": ("P", "", 5, "phosphate"),
    "NH4H2PO4": ("P", "", 5, "phosphate"),
    "KH2PO4": ("K", "P", 1, "phosphate"),
    "Ag2O": ("Ag", "", 1, "oxide"),
    "Al(OH)3": ("Al", "", 3, "hydroxide"),
    "B(OH)3": ("B", "", 3, "hydroxide"),
    "BaCO3": ("Ba", "", 2, "carbonate"),
    "BaO2": ("Ba", "", 2, "peroxide"),
    "Bi2O3": ("Bi", "", 3, "oxide"),
    "CaCO3": ("Ca", "", 2, "carbonate"),
    "Co3O4": ("Co", "", 8 / 3, "oxide"),
    "CoO": ("Co", "", 2, "oxide"),
    "Cr2O3": ("Cr", "", 3, "oxide"),
    "CuO": ("Cu", "", 2, "oxide"),
    "Fe2O3": ("Fe", "", 3, "oxide"),
    "Fe3O4": ("Fe", "", 8 / 3, "oxide"),
    "FeC2O4": ("Fe", "", 2, "oxalate"),
    "Ga2O3": ("Ga", "", 3, "oxide"),
    "GeO2": ("Ge", "", 4, "oxide"),
    "HfO2": ("Hf", "", 4, "oxide"),
    "In2O3": ("In", "", 3, "oxide"),
    "K2CO3": ("K", "", 1, "carbonate"),
    "La(OH)3": ("La", "", 3, "hydroxide"),
    "Li2CO3": ("Li", "", 1, "carbonate"),
    "LiOH": ("Li", "", 1, "hydroxide"),
    "MgO": ("Mg", "", 2, "oxide"),
    "Mn2O3": ("Mn", "", 3, "oxide"),
    "Mn3O4": ("Mn", "", 8 / 3, "oxide"),
    "MnO": ("Mn", "", 2, "oxide"),
    "MnO2": ("Mn", "", 4, "oxide"),
    "MoO3": ("Mo", "", 6, "oxide"),
    "Na2CO3": ("Na", "", 1, "carbonate"),
    "Nb2O5": ("Nb", "", 5, "oxide"),
    "NiO": ("Ni", "", 2, "oxide"),
    "PbO": ("Pb", "", 2, "oxide"),
    "Sb2O3": ("Sb", "", 3, "oxide"),
    "SiO2": ("Si", "", 4, "oxide"),
    "SnO2": ("Sn", "", 4, "oxide"),
    "SrCO3": ("Sr", "", 2, "carbonate"),
    "TiO2": ("Ti", "", 4, "oxide"),
    "V2O3": ("V", "", 3, "oxide"),
    "V2O5": ("V", "", 5, "oxide"),
    "WO3": ("W", "", 6, "oxide"),
    "Y2O3": ("Y", "", 3, "oxide"),
    "ZnO": ("Zn", "", 2, "oxide"),
    "ZrO2": ("Zr", "", 4, "oxide"),
}


def main() -> None:
    
    observed_melting_points = defaultdict(set)

    for sample in load_ledger():
        for precursor in sample["precursors"]:
            formula = precursor["formula"]
            melting_point = precursor.get("melting_point_c")

            observed_melting_points[formula].add(melting_point)

    conflicts = {
        formula: values
        for formula, values in observed_melting_points.items()
        if len(values) != 1
    }

    if conflicts:
        raise ValueError(
            f"Inconsistent melting points: {conflicts}"
        )

    melting = {
        formula: next(iter(values))
        for formula, values in observed_melting_points.items()
    }

    missing = set(melting) ^ set(CURATED)
    if missing:
        raise ValueError(f"Curated table and ledger disagree on: {sorted(missing)}")

    rows = []
    for formula, (cation, others, ox, compound) in sorted(CURATED.items()):
        el = element(cation)
        rows.append({
            "formula": formula,
            "cation": cation,
            "elements": " ".join([cation] + others.split()),
            "ox_state": round(ox, 3),
            "compound": compound,
            "melting_point_c": melting[formula],
            "electronegativity": el.electronegativity("pauling"),
            "atomic_radius_pm": el.atomic_radius,
            "atomic_number": el.atomic_number,
            "atomic_weight": round(el.atomic_weight, 3),
            "group": el.group_id,
            "period": el.period,
        })
    out = ROOT / "tables" / "precursors.csv"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {out} ({len(rows)} precursors)")


if __name__ == "__main__":
    main()
