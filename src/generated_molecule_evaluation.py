"""
Phase 6 - Evaluate GAN-generated molecules with the trained Phase 4 Dual-Head GNN.

Run from the project root:
    python src/phase6_generated_molecule_evaluation.py

Expected inputs:
    models/phase4_dual_head_gnn.pt
    results/phase5_v2_unique_valid_molecules.csv

Outputs:
    results/phase6_generated_molecule_predictions.csv
    results/phase6_generated_molecule_descriptors.csv
    results/phase6_evaluation_report.json

The generated molecules are inference-only. This script does not retrain the GNN
or add generated molecules to any training/test split.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_mean_pool


# ---------------------------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GENERATED_CSV = PROJECT_ROOT / "results" / "phase5_v2_unique_valid_molecules.csv"
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "phase4_dual_head_gnn.pt"

PREDICTIONS_PATH = PROJECT_ROOT / "results" / "phase6_generated_molecule_predictions.csv"
DESCRIPTORS_PATH = PROJECT_ROOT / "results" / "phase6_generated_molecule_descriptors.csv"
REPORT_PATH = PROJECT_ROOT / "results" / "phase6_evaluation_report.json"

BATCH_SIZE = 32
DEVICE = torch.device("cpu")

CLASS_NAMES_DEFAULT = ["Very low", "Low", "Moderate", "High"]

# These category lists and their order must match Phase 2.
ATOM_NUMBERS = [1, 6, 7, 8, 9, 15, 16, 17, 35, 53]
DEGREES = [0, 1, 2, 3, 4, 5]
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]


# ---------------------------------------------------------------------------
# Phase 4 model architecture (kept consistent with the trained checkpoint)
# ---------------------------------------------------------------------------

class DualHeadGNN(nn.Module):
    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.25,
        num_classes: int = 4,
    ):
        super().__init__()
        self.dropout = dropout
        self.node_encoder = nn.Linear(node_dim, hidden_dim)

        def make_gine():
            return GINEConv(
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                ),
                edge_dim=edge_dim,
            )

        self.conv1 = make_gine()
        self.conv2 = make_gine()
        self.conv3 = make_gine()

        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.bn3 = nn.BatchNorm1d(hidden_dim)

        self.regression_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self.classification_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, data):
        x = self.node_encoder(data.x)

        x = self.conv1(x, data.edge_index, data.edge_attr)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv2(x, data.edge_index, data.edge_attr)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv3(x, data.edge_index, data.edge_attr)
        x = self.bn3(x)
        x = F.relu(x)

        x = global_mean_pool(x, data.batch)
        x = F.dropout(x, p=self.dropout, training=self.training)

        regression_output = self.regression_head(x).view(-1)
        classification_logits = self.classification_head(x)
        return regression_output, classification_logits


# ---------------------------------------------------------------------------
# Feature encoding - same 28 node / 7 edge feature layout as Phase 2
# ---------------------------------------------------------------------------

def one_hot_with_unknown(value: Any, choices: list[Any]) -> list[float]:
    result = [0.0] * (len(choices) + 1)
    try:
        index = choices.index(value)
    except ValueError:
        index = len(choices)
    result[index] = 1.0
    return result


def atom_features(atom: Chem.Atom) -> list[float]:
    features: list[float] = []
    features += one_hot_with_unknown(atom.GetAtomicNum(), ATOM_NUMBERS)
    features += one_hot_with_unknown(atom.GetTotalDegree(), DEGREES)
    features += one_hot_with_unknown(atom.GetHybridization(), HYBRIDIZATIONS)
    features += [
        float(atom.GetFormalCharge()),
        float(atom.GetIsAromatic()),
        float(atom.IsInRing()),
        float(atom.GetTotalNumHs()),
    ]
    if len(features) != 28:
        raise ValueError(f"Expected 28 atom features, got {len(features)}")
    return features


def bond_features(bond: Chem.Bond) -> list[float]:
    features: list[float] = []
    features += one_hot_with_unknown(bond.GetBondType(), BOND_TYPES)
    features += [
        float(bond.GetIsConjugated()),
        float(bond.IsInRing()),
    ]
    if len(features) != 7:
        raise ValueError(f"Expected 7 bond features, got {len(features)}")
    return features


def molecule_to_graph(mol: Chem.Mol, graph_id: int) -> Data:
    node_rows = [atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(node_rows, dtype=torch.float)

    edge_pairs: list[list[int]] = []
    edge_rows: list[list[float]] = []

    for bond in mol.GetBonds():
        source = bond.GetBeginAtomIdx()
        target = bond.GetEndAtomIdx()
        features = bond_features(bond)

        # Phase 2 represents each chemical bond as two directed edges.
        edge_pairs.append([source, target])
        edge_rows.append(features)
        edge_pairs.append([target, source])
        edge_rows.append(features)

    if edge_pairs:
        edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_rows, dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 7), dtype=torch.float)

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        graph_id=torch.tensor([graph_id], dtype=torch.long),
    )


# ---------------------------------------------------------------------------
# Input discovery and descriptors
# ---------------------------------------------------------------------------

def find_smiles_column(df: pd.DataFrame) -> str:
    preferred = [
        "smiles",
        "SMILES",
        "canonical_smiles",
        "Canonical_SMILES",
        "canonical smiles",
    ]
    for name in preferred:
        if name in df.columns:
            return name

    for name in df.columns:
        if "smiles" in str(name).lower():
            return name

    raise ValueError(
        "Could not identify a SMILES column in the generated-molecule CSV. "
        f"Available columns: {list(df.columns)}"
    )


def calculate_descriptors(mol: Chem.Mol, smiles: str, molecule_id: int) -> dict[str, Any]:
    mw = float(Descriptors.MolWt(mol))
    logp = float(Descriptors.MolLogP(mol))
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    rotatable = int(Lipinski.NumRotatableBonds(mol))

    return {
        "molecule_id": molecule_id,
        "smiles": smiles,
        "molecular_weight": mw,
        "logP": logp,
        "TPSA": float(rdMolDescriptors.CalcTPSA(mol)),
        "HBD": hbd,
        "HBA": hba,
        "rotatable_bonds": rotatable,
        "ring_count": int(rdMolDescriptors.CalcNumRings(mol)),
        "heavy_atom_count": int(mol.GetNumHeavyAtoms()),
        "fraction_CSP3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
        "molar_refractivity": float(Descriptors.MolMR(mol)),
        "bertz_complexity": float(Descriptors.BertzCT(mol)),
        "labute_ASA": float(rdMolDescriptors.CalcLabuteASA(mol)),
        # Screening flags only; they are not evidence of safety or efficacy.
        "lipinski_mw_ok": mw <= 500,
        "lipinski_logP_ok": logp <= 5,
        "lipinski_HBD_ok": hbd <= 5,
        "lipinski_HBA_ok": hba <= 10,
        "lipinski_violations": int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10),
        "rotatable_bonds_10_or_less": rotatable <= 10,
    }


def category_from_logS(value: float) -> str:
    if value < -5:
        return "Very low"
    if value < -3:
        return "Low"
    if value < -1:
        return "Moderate"
    return "High"


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 72)
    print("PHASE 6 - GENERATED MOLECULE EVALUATION")
    print("=" * 72)
    print(f"Device: {DEVICE}")

    if not GENERATED_CSV.exists():
        raise FileNotFoundError(
            f"Generated molecule CSV not found:\n{GENERATED_CSV}\n"
            "Confirm that Phase 5 V2 has produced this file."
        )
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Phase 4 checkpoint not found:\n{CHECKPOINT_PATH}\n"
            "Train Phase 4 first or correct CHECKPOINT_PATH."
        )

    generated_df = pd.read_csv(GENERATED_CSV)
    smiles_column = find_smiles_column(generated_df)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    node_dim = int(checkpoint.get("node_dim", 28))
    edge_dim = int(checkpoint.get("edge_dim", 7))
    hidden_dim = int(checkpoint.get("hidden_dim", 128))
    dropout = float(checkpoint.get("dropout", 0.25))
    num_classes = int(checkpoint.get("num_classes", 4))
    target_mean = float(checkpoint["target_mean"])
    target_std = float(checkpoint["target_std"])
    class_names = checkpoint.get("class_names", CLASS_NAMES_DEFAULT)

    if node_dim != 28 or edge_dim != 7:
        raise ValueError(
            "Checkpoint feature dimensions do not match this Phase 2 encoder: "
            f"checkpoint node_dim={node_dim}, edge_dim={edge_dim}; expected 28 and 7."
        )
    if len(class_names) != num_classes:
        class_names = CLASS_NAMES_DEFAULT[:num_classes]

    model = DualHeadGNN(
        node_dim=node_dim,
        edge_dim=edge_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
        num_classes=num_classes,
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    graphs: list[Data] = []
    descriptor_rows: list[dict[str, Any]] = []
    metadata_rows: list[dict[str, Any]] = []
    invalid_rows: list[dict[str, Any]] = []

    seen_canonical: set[str] = set()

    for source_index, row in generated_df.iterrows():
        raw_smiles = row[smiles_column]
        if pd.isna(raw_smiles):
            invalid_rows.append({
                "source_row": int(source_index),
                "smiles": "",
                "reason": "Missing SMILES",
            })
            continue

        smiles = str(raw_smiles).strip()
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            invalid_rows.append({
                "source_row": int(source_index),
                "smiles": smiles,
                "reason": "RDKit could not parse SMILES",
            })
            continue

        canonical = Chem.MolToSmiles(mol, canonical=True)
        if canonical in seen_canonical:
            continue
        seen_canonical.add(canonical)

        molecule_id = len(graphs)
        atom_count = mol.GetNumAtoms()
        if atom_count == 0:
            invalid_rows.append({
                "source_row": int(source_index),
                "smiles": smiles,
                "reason": "Molecule contains zero atoms",
            })
            continue
        if atom_count > 55:
            invalid_rows.append({
                "source_row": int(source_index),
                "smiles": smiles,
                "reason": f"Atom count {atom_count} exceeds GAN limit of 55",
            })
            continue

        try:
            graph = molecule_to_graph(mol, molecule_id)
            if graph.x.shape[1] != node_dim or graph.edge_attr.shape[1] != edge_dim:
                raise ValueError("Feature dimensions differ from checkpoint")
            graphs.append(graph)
            descriptor_rows.append(calculate_descriptors(mol, canonical, molecule_id))
            metadata_rows.append({
                "molecule_id": molecule_id,
                "source_row": int(source_index),
                "smiles": canonical,
                "atom_count": atom_count,
                "bond_count": mol.GetNumBonds(),
            })
        except Exception as exc:
            invalid_rows.append({
                "source_row": int(source_index),
                "smiles": smiles,
                "reason": f"Feature construction error: {exc}",
            })

    if not graphs:
        raise RuntimeError("No valid molecules remained for GNN inference.")

    print(f"Rows in generated CSV: {len(generated_df)}")
    print(f"Valid unique molecules evaluated: {len(graphs)}")
    print(f"Skipped / invalid rows: {len(invalid_rows)}")
    print("Loading trained Phase 4 GNN and running inference...")

    loader = DataLoader(graphs, batch_size=BATCH_SIZE, shuffle=False)
    prediction_rows: list[dict[str, Any]] = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            reg_scaled, class_logits = model(batch)

            predicted_logS = reg_scaled.cpu().numpy() * target_std + target_mean
            probabilities = torch.softmax(class_logits, dim=1).cpu().numpy()
            predicted_classes = probabilities.argmax(axis=1)

            graph_ids = batch.graph_id.view(-1).cpu().numpy()

            for local_index, graph_id in enumerate(graph_ids):
                predicted_class = int(predicted_classes[local_index])
                probs = probabilities[local_index]
                row_meta = metadata_rows[int(graph_id)]

                result = {
                    **row_meta,
                    "predicted_logS": float(predicted_logS[local_index]),
                    "predicted_class": class_names[predicted_class],
                    "predicted_class_id": predicted_class,
                    "class_implied_by_predicted_logS": category_from_logS(
                        float(predicted_logS[local_index])
                    ),
                    "class_head_confidence": float(probs[predicted_class]),
                }
                for class_index, class_name in enumerate(class_names):
                    result[f"probability_{str(class_name).lower().replace(' ', '_')}"] = float(
                        probs[class_index]
                    )
                prediction_rows.append(result)

    predictions_df = pd.DataFrame(prediction_rows).sort_values("molecule_id")
    descriptors_df = pd.DataFrame(descriptor_rows).sort_values("molecule_id")

    # Preserve the input generated CSV's useful metadata where practical.
    predictions_df.to_csv(PREDICTIONS_PATH, index=False)
    descriptors_df.to_csv(DESCRIPTORS_PATH, index=False)

    class_counts = predictions_df["predicted_class"].value_counts().to_dict()
    descriptor_summary = {
        "mean_predicted_logS": float(predictions_df["predicted_logS"].mean()),
        "median_predicted_logS": float(predictions_df["predicted_logS"].median()),
        "min_predicted_logS": float(predictions_df["predicted_logS"].min()),
        "max_predicted_logS": float(predictions_df["predicted_logS"].max()),
        "mean_class_confidence": float(predictions_df["class_head_confidence"].mean()),
        "mean_molecular_weight": float(descriptors_df["molecular_weight"].mean()),
        "mean_logP": float(descriptors_df["logP"].mean()),
        "mean_TPSA": float(descriptors_df["TPSA"].mean()),
        "lipinski_zero_violations": int((descriptors_df["lipinski_violations"] == 0).sum()),
        "lipinski_one_or_fewer_violations": int((descriptors_df["lipinski_violations"] <= 1).sum()),
    }

    report = {
        "phase": 6,
        "purpose": "Inference-only evaluation of unique valid GAN-generated molecules using the trained Phase 4 dual-head GNN.",
        "generated_csv": str(GENERATED_CSV.relative_to(PROJECT_ROOT)),
        "checkpoint": str(CHECKPOINT_PATH.relative_to(PROJECT_ROOT)),
        "device": str(DEVICE),
        "input_rows": int(len(generated_df)),
        "evaluated_unique_valid_molecules": int(len(predictions_df)),
        "skipped_or_invalid_rows": int(len(invalid_rows)),
        "class_names": list(class_names),
        "class_prediction_counts": {str(k): int(v) for k, v in class_counts.items()},
        "prediction_summary": descriptor_summary,
        "notes": [
            "Generated molecules were used only for inference; the GNN was not retrained.",
            "The classification head prediction is independent of the category derived from the regression output.",
            "Lipinski and rotatable-bond indicators are heuristic screening flags, not proof of drug-likeness, safety, or efficacy.",
            "Predictions are model estimates and require experimental validation.",
        ],
        "invalid_rows": invalid_rows,
        "outputs": [
            str(PREDICTIONS_PATH.relative_to(PROJECT_ROOT)),
            str(DESCRIPTORS_PATH.relative_to(PROJECT_ROOT)),
            str(REPORT_PATH.relative_to(PROJECT_ROOT)),
        ],
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nPHASE 6 COMPLETE")
    print("-" * 72)
    print(f"Evaluated molecules: {len(predictions_df)}")
    print(f"Skipped / invalid: {len(invalid_rows)}")
    print("\nPredicted category counts:")
    for class_name in class_names:
        print(f"  {class_name}: {class_counts.get(class_name, 0)}")
    print("\nPrediction summary:")
    for key, value in descriptor_summary.items():
        print(f"  {key}: {value}")
    print("\nSaved files:")
    print(f"  {PREDICTIONS_PATH}")
    print(f"  {DESCRIPTORS_PATH}")
    print(f"  {REPORT_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nPHASE 6 FAILED: {error}", file=sys.stderr)
        raise
