
from pathlib import Path
import json
import numpy as np
import pandas as pd

from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem

# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

INPUT_FILE = DATA_DIR / "phase1_audited_dataset.csv"

SMILES_COL = "smiles"
TARGET_COL = "measured log solubility in mols per litre"

FP_RADIUS = 2
FP_BITS = 2048

# Atom feature categories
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


def one_hot(value, choices):
    result = [0.0] * (len(choices) + 1)

    try:
        index = choices.index(value)
    except ValueError:
        index = len(choices)

    result[index] = 1.0
    return result


def atom_features(atom):
    features = []

    features += one_hot(atom.GetAtomicNum(), ATOM_NUMBERS)
    features += one_hot(atom.GetTotalDegree(), DEGREES)
    features += one_hot(atom.GetHybridization(), HYBRIDIZATIONS)

    features += [
        float(atom.GetFormalCharge()),
        float(atom.GetIsAromatic()),
        float(atom.IsInRing()),
        float(atom.GetTotalNumHs())
    ]

    return np.array(features, dtype=np.float32)


def bond_features(bond):
    features = one_hot(bond.GetBondType(), BOND_TYPES)

    features += [
        float(bond.GetIsConjugated()),
        float(bond.IsInRing())
    ]

    return np.array(features, dtype=np.float32)


def calculate_descriptors(mol):
    return {
        "MolWt": Descriptors.MolWt(mol),
        "ExactMolWt": Descriptors.ExactMolWt(mol),
        "MolLogP": Descriptors.MolLogP(mol),
        "TPSA": rdMolDescriptors.CalcTPSA(mol),
        "NumHDonors": rdMolDescriptors.CalcNumHBD(mol),
        "NumHAcceptors": rdMolDescriptors.CalcNumHBA(mol),
        "NumRotatableBonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "NumAromaticRings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "NumAliphaticRings": rdMolDescriptors.CalcNumAliphaticRings(mol),
        "RingCount": Descriptors.RingCount(mol),
        "FractionCSP3": rdMolDescriptors.CalcFractionCSP3(mol),
        "HeavyAtomCount": mol.GetNumHeavyAtoms(),
        "FormalCharge": Chem.GetFormalCharge(mol)
    }


def main():

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Cannot find {INPUT_FILE}. Run Phase 1 first."
        )

    df = pd.read_csv(INPUT_FILE)

    required = [SMILES_COL, TARGET_COL]

    for column in required:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    descriptor_rows = []
    fingerprint_rows = []
    metadata_rows = []

    all_nodes = []
    all_edges = []
    all_edge_features = []

    graph_ptr = [0]
    edge_ptr = [0]

    node_offset = 0
    edge_offset = 0

    skipped = []

    for index, row in df.iterrows():

        smiles = str(row[SMILES_COL]).strip()
        target = float(row[TARGET_COL])

        mol = Chem.MolFromSmiles(smiles)

        if mol is None or not np.isfinite(target):
            skipped.append(index)
            continue

        canonical = Chem.MolToSmiles(mol, canonical=True)

        compound_id = (
            row["Compound ID"]
            if "Compound ID" in df.columns
            else f"molecule_{index}"
        )

        # 1. Molecular descriptors
        descriptor_rows.append({
            "row_index": index,
            "Compound ID": compound_id,
            "smiles": canonical,
            TARGET_COL: target,
            **calculate_descriptors(mol)
        })

        # 2. Morgan fingerprints
        fp = AllChem.GetMorganFingerprintAsBitVect(
            mol,
            radius=FP_RADIUS,
            nBits=FP_BITS
        )

        fp_array = np.zeros(FP_BITS, dtype=np.int8)
        DataStructs.ConvertToNumpyArray(fp, fp_array)

        fingerprint_rows.append(fp_array)

        # 3. Molecular graph nodes
        node_matrix = np.vstack([
            atom_features(atom)
            for atom in mol.GetAtoms()
        ])

        all_nodes.append(node_matrix)

        # 4. Molecular graph edges
        sources = []
        destinations = []
        edge_attributes = []

        for bond in mol.GetBonds():

            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()

            bf = bond_features(bond)

            # Both directions for an undirected chemical bond
            sources.extend([i, j])
            destinations.extend([j, i])

            edge_attributes.extend([bf, bf])

        edge_index = np.array(
            [sources, destinations],
            dtype=np.int64
        )

        if len(edge_attributes) > 0:
            edge_attr = np.vstack(edge_attributes)
        else:
            edge_attr = np.empty((0, len(BOND_TYPES) + 3),
                                 dtype=np.float32)

        all_edges.append(edge_index + node_offset)
        all_edge_features.append(edge_attr)

        node_offset += node_matrix.shape[0]
        edge_offset += edge_index.shape[1]

        graph_ptr.append(node_offset)
        edge_ptr.append(edge_offset)

        metadata_rows.append({
            "graph_index": len(metadata_rows),
            "row_index": index,
            "Compound ID": compound_id,
            "smiles": canonical,
            TARGET_COL: target,
            "num_nodes": node_matrix.shape[0],
            "num_directed_edges": edge_index.shape[1]
        })

    if not descriptor_rows:
        raise RuntimeError("No valid molecules were processed.")

    # Save descriptors
    descriptors_df = pd.DataFrame(descriptor_rows)

    descriptors_df.to_csv(
        DATA_DIR / "molecular_descriptors.csv",
        index=False
    )

    # Save fingerprints
    fingerprint_matrix = np.vstack(fingerprint_rows)

    fingerprint_columns = [
        f"FP_{i}" for i in range(FP_BITS)
    ]

    fingerprints_df = pd.DataFrame(
        fingerprint_matrix,
        columns=fingerprint_columns
    )

    fingerprints_df.insert(
        0,
        "Compound ID",
        [m["Compound ID"] for m in metadata_rows]
    )

    fingerprints_df.insert(
        0,
        "row_index",
        [m["row_index"] for m in metadata_rows]
    )

    fingerprints_df.to_csv(
        DATA_DIR / "morgan_fingerprints.csv",
        index=False
    )

    # Combine graph arrays
    node_features = np.concatenate(all_nodes, axis=0)

    edge_index = np.concatenate(all_edges, axis=1)

    edge_features = np.concatenate(
        all_edge_features,
        axis=0
    )

    np.savez_compressed(
        DATA_DIR / "graph_data.npz",
        node_features=node_features,
        edge_index=edge_index,
        edge_features=edge_features,
        graph_ptr=np.array(graph_ptr),
        edge_ptr=np.array(edge_ptr),
        y=np.array(
            [m[TARGET_COL] for m in metadata_rows],
            dtype=np.float32
        )
    )

    # Save graph metadata
    metadata_df = pd.DataFrame(metadata_rows)

    metadata_df.to_csv(
        DATA_DIR / "graph_metadata.csv",
        index=False
    )

    # Report
    report = {
        "input_rows": len(df),
        "processed_molecules": len(metadata_df),
        "skipped_rows": len(skipped),
        "descriptor_features": len(
            descriptors_df.columns
        ) - 4,
        "fingerprint_bits": FP_BITS,
        "graph_count": len(metadata_df),
        "total_nodes": int(node_features.shape[0]),
        "total_directed_edges": int(edge_index.shape[1]),
        "atom_feature_dimensions": int(node_features.shape[1]),
        "bond_feature_dimensions": int(edge_features.shape[1]),
        "ESOL_prediction_used_as_feature": False,
        "duplicate_molecules_removed": 0
    }

    with open(
        RESULTS_DIR / "phase2_feature_report.txt",
        "w"
    ) as f:
        json.dump(report, f, indent=4)

    if skipped:
        pd.DataFrame({
            "skipped_row_index": skipped
        }).to_csv(
            DATA_DIR / "phase2_skipped_rows.csv",
            index=False
        )

    print("\nPHASE 2 COMPLETED SUCCESSFULLY")
    print("--------------------------------")

    print(json.dumps(report, indent=4))

    print("\nGenerated files:")
    print("molecular_descriptors.csv")
    print("morgan_fingerprints.csv")
    print("graph_data.npz")
    print("graph_metadata.csv")
    print("phase2_feature_report.txt")


if __name__ == "__main__":
    main()
