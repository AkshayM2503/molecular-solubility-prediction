"""
Phase 1: audit and exploratory data analysis for the Delaney-style solubility dataset.

Expected input:
    data/raw/delaney-processed.csv

Run from the project root:
    python src/phase1_eda.py
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

try:
    from rdkit import Chem, rdBase
    from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
except ImportError as exc:
    raise SystemExit(
        "RDKit is required. Install it with: python -m pip install rdkit"
    ) from exc


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "raw" / "delaney-processed.csv"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "results" / "figures"
REPORTS = ROOT / "results"

# Exact column names in the uploaded dataset.
ID_COL = "Compound ID"
SMILES_COL = "smiles"
TARGET_COL = "measured log solubility in mols per litre"
ESOL_COL = "ESOL predicted log solubility in mols per litre"

REQUIRED = [ID_COL, SMILES_COL, TARGET_COL]


def canonicalize_smiles(value):
    """Return canonical isomeric SMILES, or None for an invalid input."""
    if pd.isna(value):
        return None
    mol = Chem.MolFromSmiles(str(value).strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def main():
    if not INPUT.exists():
        raise SystemExit(
            f"Dataset not found: {INPUT}\n"
            "Copy delaney-processed.csv into data/raw/ and rerun."
        )

    PROCESSED.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT)
    missing_columns = [c for c in REQUIRED if c not in df.columns]
    if missing_columns:
        raise SystemExit(f"Missing required columns: {missing_columns}")

    # Normalize SMILES whitespace before validating or comparing structures.
    df[SMILES_COL] = df[SMILES_COL].astype("string").str.strip()
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")

    # RDKit validation and canonical structure audit.
    df["canonical_smiles"] = df[SMILES_COL].map(canonicalize_smiles)
    df["smiles_valid"] = df["canonical_smiles"].notna()

    invalid_count = int((~df["smiles_valid"]).sum())
    missing_target_count = int(df[TARGET_COL].isna().sum())
    exact_duplicate_rows = int(df.duplicated().sum())
    duplicate_raw_smiles_rows = int(df[SMILES_COL].duplicated(keep=False).sum())

    valid = df[df["smiles_valid"] & df[TARGET_COL].notna()].copy()
    unique_canonical = int(valid["canonical_smiles"].nunique())
    canonical_duplicate_excess = int(len(valid) - unique_canonical)
    canonical_duplicate_rows = int(
        valid.duplicated("canonical_smiles", keep=False).sum()
    )

    # These are project-defined bins, not universal scientific cutoffs.
    # Bins: LogS < -5; [-5,-3); [-3,-1); >= -1.
    bins = [-np.inf, -5.0, -3.0, -1.0, np.inf]
    labels = ["Very low", "Low", "Moderate", "High"]
    valid["solubility_class"] = pd.cut(
        valid[TARGET_COL],
        bins=bins,
        labels=labels,
        right=False,
        include_lowest=True,
    )

    # Dataset summary.
    numeric_summary = valid.select_dtypes(include=np.number).describe().T
    numeric_summary.to_csv(REPORTS / "numeric_summary.csv")

    class_counts = (
        valid["solubility_class"]
        .value_counts()
        .reindex(labels, fill_value=0)
        .rename_axis("solubility_class")
        .reset_index(name="count")
    )
    class_counts.to_csv(REPORTS / "solubility_class_counts.csv", index=False)

    # Audit duplicate canonical structures and show target variation within them.
    duplicate_structures = (
        valid[valid.duplicated("canonical_smiles", keep=False)]
        .sort_values("canonical_smiles")
        [[ID_COL, SMILES_COL, "canonical_smiles", TARGET_COL]]
    )
    duplicate_structures.to_csv(
        REPORTS / "canonical_structure_duplicates.csv", index=False
    )

    # Preserve the full audited dataset. Do not silently drop repeated structures
    # until we decide how to handle repeated measurements and data splitting.
    valid.to_csv(PROCESSED / "phase1_audited_dataset.csv", index=False)

    # Figures.
    sns.set_theme(context="notebook", style="whitegrid")

    plt.figure(figsize=(9, 5))
    sns.histplot(valid[TARGET_COL], bins=35, kde=True)
    plt.xlabel("Measured LogS (log10 mol/L)")
    plt.title("Distribution of measured aqueous solubility")
    plt.tight_layout()
    plt.savefig(FIGURES / "target_distribution.png", dpi=160)
    plt.close()

    numeric_for_corr = valid.select_dtypes(include=np.number)
    if TARGET_COL in numeric_for_corr.columns and numeric_for_corr.shape[1] >= 2:
        plt.figure(figsize=(10, 7))
        sns.heatmap(numeric_for_corr.corr(), cmap="vlag", center=0, annot=False)
        plt.title("Numeric feature correlation matrix")
        plt.tight_layout()
        plt.savefig(FIGURES / "numeric_correlation_heatmap.png", dpi=160)
        plt.close()

    if "Molecular Weight" in valid.columns:
        plt.figure(figsize=(8, 5))
        sns.scatterplot(
            data=valid, x="Molecular Weight", y=TARGET_COL, alpha=0.65
        )
        plt.title("Molecular weight versus measured LogS")
        plt.tight_layout()
        plt.savefig(FIGURES / "molecular_weight_vs_logS.png", dpi=160)
        plt.close()

    report = {
        "input_file": str(INPUT),
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_names": list(df.columns),
        "missing_values_by_column": {
            str(k): int(v) for k, v in df.isna().sum().items()
        },
        "exact_duplicate_rows": exact_duplicate_rows,
        "duplicate_raw_smiles_rows_including_repeats": duplicate_raw_smiles_rows,
        "invalid_smiles": invalid_count,
        "missing_or_non_numeric_target": missing_target_count,
        "valid_rows_with_target": int(len(valid)),
        "unique_canonical_structures": unique_canonical,
        "rows_in_excess_of_unique_canonical_structures": canonical_duplicate_excess,
        "rows_in_canonical_duplicate_groups": canonical_duplicate_rows,
        "target_column": TARGET_COL,
        "target_statistics": {
            "mean": float(valid[TARGET_COL].mean()),
            "std": float(valid[TARGET_COL].std()),
            "min": float(valid[TARGET_COL].min()),
            "median": float(valid[TARGET_COL].median()),
            "max": float(valid[TARGET_COL].max()),
        },
        "classification_bins": {
            "Very low": "LogS < -5",
            "Low": "-5 <= LogS < -3",
            "Moderate": "-3 <= LogS < -1",
            "High": "LogS >= -1",
        },
        "classification_counts": {
            str(row["solubility_class"]): int(row["count"])
            for _, row in class_counts.iterrows()
        },
        "rdkit_version": rdBase.rdkitVersion,
        "leakage_warning": (
            f"Do not use '{ESOL_COL}' as an input feature when predicting "
            f"'{TARGET_COL}'. It is an existing ESOL prediction and would "
            "make the benchmark unfair / potentially leaky."
        ),
    }
    (REPORTS / "phase1_audit_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\n=== PHASE 1 DATA AUDIT ===")
    print(f"Rows / columns: {len(df)} / {len(df.columns)}")
    print(f"Missing target values: {missing_target_count}")
    print(f"Invalid SMILES: {invalid_count}")
    print(f"Exact duplicate rows: {exact_duplicate_rows}")
    print(f"Unique canonical structures: {unique_canonical}")
    print(f"Rows in excess of unique structures: {canonical_duplicate_excess}")
    print("\nMeasured LogS summary:")
    print(valid[TARGET_COL].describe().to_string())
    print("\nProject-defined class counts:")
    print(class_counts.to_string(index=False))
    print("\nSaved:")
    print(f"  {PROCESSED / 'phase1_audited_dataset.csv'}")
    print(f"  {REPORTS / 'phase1_audit_report.json'}")
    print(f"  {REPORTS / 'numeric_summary.csv'}")
    print(f"  {REPORTS / 'solubility_class_counts.csv'}")
    print(f"  {REPORTS / 'canonical_structure_duplicates.csv'}")
    print(f"  Figures: {FIGURES}")


if __name__ == "__main__":
    main()
