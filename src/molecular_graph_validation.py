
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

graph_file = ROOT / "data/processed/graph_data.npz"
metadata_file = ROOT / "data/processed/graph_metadata.csv"

data = np.load(graph_file)
metadata = pd.read_csv(metadata_file)

node_features = data["node_features"]
edge_features = data["edge_features"]
edge_index = data["edge_index"]
graph_ptr = data["graph_ptr"]
edge_ptr = data["edge_ptr"]

num_graphs = len(graph_ptr) - 1

num_nodes = np.diff(graph_ptr)
num_edges_directed = np.diff(edge_ptr)

# Each chemical bond is normally represented by two directed edges.
num_bonds = num_edges_directed // 2

print("=" * 60)
print("PHASE 5 - MOLECULAR GRAPH AUDIT")
print("=" * 60)

print("\nDataset dimensions")
print("Number of molecular graphs:", num_graphs)
print("Node feature dimensions:", node_features.shape[1])
print("Edge feature dimensions:", edge_features.shape[1])
print("Total nodes:", node_features.shape[0])
print("Total directed edges:", edge_features.shape[0])

print("\nMolecular graph size statistics")
print("Minimum atoms:", int(num_nodes.min()))
print("Maximum atoms:", int(num_nodes.max()))
print("Mean atoms:", round(float(num_nodes.mean()), 2))
print("Median atoms:", float(np.median(num_nodes)))

print("\nBond statistics")
print("Minimum bonds:", int(num_bonds.min()))
print("Maximum bonds:", int(num_bonds.max()))
print("Mean bonds:", round(float(num_bonds.mean()), 2))

print("\nNode feature ranges")
print("Minimum:", float(node_features.min()))
print("Maximum:", float(node_features.max()))

print("\nEdge feature ranges")
print("Minimum:", float(edge_features.min()))
print("Maximum:", float(edge_features.max()))

print("\nNode feature matrix shape:", node_features.shape)
print("Edge feature matrix shape:", edge_features.shape)

print("\nLargest 10 molecular graphs (atom counts):")
print(sorted(num_nodes.tolist(), reverse=True)[:10])

print("\nMetadata columns:")
print(metadata.columns.tolist())

print("\nExample molecular records:")
print(metadata[["smiles"]].head(5).to_string(index=False))

print("\n" + "=" * 60)
print("GRAPH AUDIT COMPLETED")
print("=" * 60)
