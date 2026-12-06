
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_mean_pool


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

GRAPH_FILE = ROOT / "data/processed/graph_data.npz"
METADATA_FILE = ROOT / "data/processed/graph_metadata.csv"
SPLIT_FILE = ROOT / "results/phase3_scaffold_split.csv"

MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
BATCH_SIZE = 32
EPOCHS = 200
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
DROPOUT = 0.25
PATIENCE = 25
VALIDATION_SIZE = 0.20

NUM_CLASSES = 4
CLASSIFICATION_LOSS_WEIGHT = 1.0

DEVICE = torch.device("cpu")


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


set_seed(RANDOM_SEED)

print("=" * 65)
print("PHASE 4 - DUAL-HEAD MOLECULAR GNN")
print("=" * 65)
print("Device:", DEVICE)


# ============================================================
# 3. LOAD GRAPH DATA
# ============================================================

for file_path in [GRAPH_FILE, METADATA_FILE, SPLIT_FILE]:
    if not file_path.exists():
        raise FileNotFoundError(f"Required file not found: {file_path}")

graph_data = np.load(GRAPH_FILE)

node_features = graph_data["node_features"].astype(np.float32)
edge_index_all = graph_data["edge_index"].astype(np.int64)
edge_features_all = graph_data["edge_features"].astype(np.float32)

graph_ptr = graph_data["graph_ptr"].astype(np.int64)
edge_ptr = graph_data["edge_ptr"].astype(np.int64)

targets = graph_data["y"].astype(np.float32).reshape(-1)

metadata = pd.read_csv(METADATA_FILE)
split_df = pd.read_csv(SPLIT_FILE)

print("\nLoaded graph data:")
print("Node feature shape:", node_features.shape)
print("Edge feature shape:", edge_features_all.shape)
print("Number of graphs:", len(graph_ptr) - 1)
print("Metadata rows:", len(metadata))


# ============================================================
# 4. VALIDATE AND ALIGN GRAPH METADATA
# ============================================================

required_metadata = {"graph_index", "row_index", "smiles"}
required_split = {"row_index", "split"}

if not required_metadata.issubset(metadata.columns):
    raise ValueError(
        f"Metadata must contain: {required_metadata}. "
        f"Found: {list(metadata.columns)}"
    )

if not required_split.issubset(split_df.columns):
    raise ValueError(
        f"Split file must contain: {required_split}. "
        f"Found: {list(split_df.columns)}"
    )

num_graphs = len(graph_ptr) - 1

if len(metadata) != num_graphs or len(targets) != num_graphs:
    raise ValueError(
        "Graph count, metadata count, and target count do not match."
    )

metadata = metadata.sort_values("graph_index").reset_index(drop=True)

if not np.array_equal(
    metadata["graph_index"].to_numpy(),
    np.arange(num_graphs)
):
    raise ValueError("Graph metadata indices are not consecutive.")

if metadata["row_index"].duplicated().any():
    raise ValueError("Duplicate row_index values in graph metadata.")

if split_df["row_index"].duplicated().any():
    raise ValueError("Duplicate row_index values in Phase 3 split file.")

split_df["split"] = split_df["split"].astype(str).str.lower().str.strip()

if not set(split_df["split"].unique()).issubset({"train", "test"}):
    raise ValueError(
        "Phase 3 split file must contain only train and test labels."
    )

split_lookup = split_df.set_index("row_index")["split"].to_dict()

metadata["split"] = metadata["row_index"].map(split_lookup)

if metadata["split"].isna().any():
    missing = metadata.loc[
        metadata["split"].isna(), "row_index"
    ].tolist()

    raise ValueError(
        f"{len(missing)} graph rows could not be matched "
        f"to the Phase 3 split. Examples: {missing[:10]}"
    )

# Ensure that no Phase 3 split rows are missing from graph metadata.
missing_graph_rows = set(split_df["row_index"]) - set(metadata["row_index"])

if missing_graph_rows:
    raise ValueError(
        f"{len(missing_graph_rows)} Phase 3 rows are missing "
        "from graph metadata."
    )

print("\nPhase 3 split alignment:")
print(metadata["split"].value_counts())


# ============================================================
# 5. CLASSIFICATION LABELS
# ============================================================

def classify_solubility(log_s):
    if log_s < -5:
        return 0
    elif log_s < -3:
        return 1
    elif log_s < -1:
        return 2
    else:
        return 3


class_names = [
    "Very low",
    "Low",
    "Moderate",
    "High",
]

class_labels = np.array(
    [classify_solubility(value) for value in targets],
    dtype=np.int64,
)

metadata["measured_logS"] = targets
metadata["class_label"] = class_labels

print("\nClassification distribution:")
for class_id, class_name in enumerate(class_names):
    count = int(np.sum(class_labels == class_id))
    print(f"{class_name}: {count}")


# ============================================================
# 6. SCAFFOLD-AWARE TRAIN / VALIDATION / TEST SPLIT
# ============================================================

train_indices = np.where(
    metadata["split"].to_numpy() == "train"
)[0]

test_indices = np.where(
    metadata["split"].to_numpy() == "test"
)[0]

# Use the original scaffold column if available.
if "scaffold" in split_df.columns:
    scaffold_lookup = split_df.set_index("row_index")["scaffold"].to_dict()

    metadata["scaffold"] = metadata["row_index"].map(scaffold_lookup)

else:
    # Fallback: calculate Bemis-Murcko scaffolds from SMILES.
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    def get_scaffold(smiles):
        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")

        scaffold = MurckoScaffold.MurckoScaffoldSmiles(
            mol=mol,
            includeChirality=False,
        )

        return scaffold if scaffold else f"ACYCLIC_{smiles}"

    metadata["scaffold"] = metadata["smiles"].apply(get_scaffold)

if metadata["scaffold"].isna().any():
    raise ValueError("Missing scaffold values detected.")

# Create validation set exclusively from the Phase 3 training set.
train_groups = metadata.iloc[train_indices]["scaffold"].to_numpy()

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_SEED,
)

train_local, val_local = next(
    splitter.split(train_indices, groups=train_groups)
)

final_train_indices = train_indices[train_local]
val_indices = train_indices[val_local]

# Verify no scaffold overlap.
train_scaffolds = set(metadata.iloc[final_train_indices]["scaffold"])
val_scaffolds = set(metadata.iloc[val_indices]["scaffold"])
test_scaffolds = set(metadata.iloc[test_indices]["scaffold"])

assert train_scaffolds.isdisjoint(val_scaffolds)
assert train_scaffolds.isdisjoint(test_scaffolds)
assert val_scaffolds.isdisjoint(test_scaffolds)

print("\nFinal dataset split:")
print("Training graphs:", len(final_train_indices))
print("Validation graphs:", len(val_indices))
print("Test graphs:", len(test_indices))
print("Scaffold overlap: None")


# ============================================================
# 7. BUILD PYTORCH GEOMETRIC GRAPHS
# ============================================================

node_dim = node_features.shape[1]
edge_dim = edge_features_all.shape[1]

print("\nFeature dimensions:")
print("Node features:", node_dim)
print("Edge features:", edge_dim)


def build_graph(index):
    node_start = graph_ptr[index]
    node_end = graph_ptr[index + 1]

    edge_start = edge_ptr[index]
    edge_end = edge_ptr[index + 1]

    x = torch.tensor(
        node_features[node_start:node_end],
        dtype=torch.float32,
    )

    # Convert global concatenated node indices into local indices.
    local_edge_index = (
        edge_index_all[:, edge_start:edge_end] - node_start
    )

    edge_index = torch.tensor(
        local_edge_index,
        dtype=torch.long,
    )

    edge_attr = torch.tensor(
        edge_features_all[edge_start:edge_end],
        dtype=torch.float32,
    )

    y_reg = torch.tensor(
        [targets[index]],
        dtype=torch.float32,
    )

    y_cls = torch.tensor(
        [class_labels[index]],
        dtype=torch.long,
    )

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y_reg=y_reg,
        y_cls=y_cls,
        graph_id=torch.tensor([index], dtype=torch.long),
    )


dataset = [build_graph(i) for i in range(num_graphs)]

train_dataset = [dataset[i] for i in final_train_indices]
val_dataset = [dataset[i] for i in val_indices]
test_dataset = [dataset[i] for i in test_indices]

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

print("\nPyTorch Geometric datasets created successfully.")


# ============================================================
# 8. STANDARDIZE REGRESSION TARGET
# ============================================================

# Statistics are calculated from the training set only.
y_train = targets[final_train_indices]

target_mean = float(np.mean(y_train))
target_std = float(np.std(y_train))

if target_std < 1e-8:
    raise ValueError("Training target standard deviation is too small.")

for graph in dataset:
    graph.y_reg = (
        graph.y_reg - target_mean
    ) / target_std

print("\nRegression target scaling:")
print("Training mean:", target_mean)
print("Training standard deviation:", target_std)


# ============================================================
# 9. DUAL-HEAD GNN ARCHITECTURE
# ============================================================

class DualHeadGNN(nn.Module):

    def __init__(
        self,
        node_dim,
        edge_dim,
        hidden_dim=128,
        dropout=0.25,
        num_classes=4,
    ):
        super().__init__()

        self.dropout = dropout

        self.node_encoder = nn.Linear(
            node_dim,
            hidden_dim,
        )

        self.conv1 = GINEConv(
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            ),
            edge_dim=edge_dim,
        )

        self.conv2 = GINEConv(
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            ),
            edge_dim=edge_dim,
        )

        self.conv3 = GINEConv(
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            ),
            edge_dim=edge_dim,
        )

        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.bn3 = nn.BatchNorm1d(hidden_dim)

        # Regression head: predicts continuous LogS.
        self.regression_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

        # Classification head: predicts four classes.
        self.classification_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, data):

        x = self.node_encoder(data.x)

        x = self.conv1(
            x,
            data.edge_index,
            data.edge_attr,
        )
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training,
        )

        x = self.conv2(
            x,
            data.edge_index,
            data.edge_attr,
        )
        x = self.bn2(x)
        x = F.relu(x)
        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training,
        )

        x = self.conv3(
            x,
            data.edge_index,
            data.edge_attr,
        )
        x = self.bn3(x)
        x = F.relu(x)

        # Convert atom-level embeddings into molecule-level embeddings.
        x = global_mean_pool(x, data.batch)

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training,
        )

        log_s_prediction = self.regression_head(x).view(-1)

        class_logits = self.classification_head(x)

        return log_s_prediction, class_logits


model = DualHeadGNN(
    node_dim=node_dim,
    edge_dim=edge_dim,
    hidden_dim=128,
    dropout=DROPOUT,
    num_classes=NUM_CLASSES,
).to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

regression_loss_fn = nn.MSELoss()
classification_loss_fn = nn.CrossEntropyLoss()

print("\nModel architecture:")
print(model)


# ============================================================
# 10. TRAINING AND EVALUATION HELPERS
# ============================================================

def run_epoch(loader, training=True):

    model.train() if training else model.eval()

    total_loss = 0.0
    total_reg_loss = 0.0
    total_cls_loss = 0.0
    total_graphs = 0

    all_reg_predictions = []
    all_reg_targets = []

    all_cls_predictions = []
    all_cls_targets = []

    context = torch.enable_grad() if training else torch.no_grad()

    with context:

        for batch in loader:

            batch = batch.to(DEVICE)

            if training:
                optimizer.zero_grad()

            reg_prediction, cls_logits = model(batch)

            reg_loss = regression_loss_fn(
                reg_prediction,
                batch.y_reg.view(-1),
            )

            cls_loss = classification_loss_fn(
                cls_logits,
                batch.y_cls.view(-1),
            )

            loss = (
                reg_loss
                + CLASSIFICATION_LOSS_WEIGHT * cls_loss
            )

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0,
                )

                optimizer.step()

            batch_size = batch.num_graphs

            total_loss += loss.item() * batch_size
            total_reg_loss += reg_loss.item() * batch_size
            total_cls_loss += cls_loss.item() * batch_size

            total_graphs += batch_size

            all_reg_predictions.extend(
                reg_prediction.detach().cpu().numpy()
            )

            all_reg_targets.extend(
                batch.y_reg.detach().cpu().numpy()
            )

            all_cls_predictions.extend(
                cls_logits.argmax(dim=1).detach().cpu().numpy()
            )

            all_cls_targets.extend(
                batch.y_cls.detach().cpu().numpy()
            )

    return {
        "loss": total_loss / total_graphs,
        "reg_loss": total_reg_loss / total_graphs,
        "cls_loss": total_cls_loss / total_graphs,
        "reg_predictions": np.array(all_reg_predictions),
        "reg_targets": np.array(all_reg_targets),
        "cls_predictions": np.array(all_cls_predictions),
        "cls_targets": np.array(all_cls_targets),
    }


# ============================================================
# 11. MODEL TRAINING WITH EARLY STOPPING
# ============================================================

best_val_loss = float("inf")
epochs_without_improvement = 0

best_model_path = MODEL_DIR / "phase4_dual_head_gnn.pt"

history = []

print("\nStarting GNN training...")
print("=" * 65)

for epoch in range(1, EPOCHS + 1):

    train_metrics = run_epoch(
        train_loader,
        training=True,
    )

    val_metrics = run_epoch(
        val_loader,
        training=False,
    )

    history.append({
        "epoch": epoch,
        "train_loss": train_metrics["loss"],
        "train_reg_loss": train_metrics["reg_loss"],
        "train_cls_loss": train_metrics["cls_loss"],
        "val_loss": val_metrics["loss"],
        "val_reg_loss": val_metrics["reg_loss"],
        "val_cls_loss": val_metrics["cls_loss"],
    })

    if epoch == 1 or epoch % 10 == 0:
        print(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Reg: {val_metrics['reg_loss']:.4f} | "
            f"Val Cls: {val_metrics['cls_loss']:.4f}"
        )

    if val_metrics["loss"] < best_val_loss:

        best_val_loss = val_metrics["loss"]
        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "node_dim": node_dim,
                "edge_dim": edge_dim,
                "hidden_dim": 128,
                "dropout": DROPOUT,
                "num_classes": NUM_CLASSES,
                "target_mean": target_mean,
                "target_std": target_std,
                "class_names": class_names,
            },
            best_model_path,
        )

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print(
            f"\nEarly stopping at epoch {epoch}. "
            f"Best validation loss: {best_val_loss:.4f}"
        )
        break


# Save training history.
history_df = pd.DataFrame(history)

history_df.to_csv(
    RESULT_DIR / "phase4_training_history.csv",
    index=False,
)

print("\nTraining completed.")
print("Best model:", best_model_path)


# ============================================================
# 12. LOAD BEST MODEL
# ============================================================

checkpoint = torch.load(
    best_model_path,
    map_location=DEVICE,
    weights_only=True,
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Best checkpoint loaded.")


# ============================================================
# 13. TEST SET EVALUATION
# ============================================================

test_metrics = run_epoch(
    test_loader,
    training=False,
)

# Convert standardized regression predictions back to LogS.
predicted_log_s = (
    test_metrics["reg_predictions"] * target_std
) + target_mean

actual_log_s = (
    test_metrics["reg_targets"] * target_std
) + target_mean

predicted_classes = test_metrics["cls_predictions"]
actual_classes = test_metrics["cls_targets"]

r2 = r2_score(actual_log_s, predicted_log_s)

mae = mean_absolute_error(
    actual_log_s,
    predicted_log_s,
)

rmse = np.sqrt(
    mean_squared_error(actual_log_s, predicted_log_s)
)

accuracy = accuracy_score(
    actual_classes,
    predicted_classes,
)

macro_f1 = f1_score(
    actual_classes,
    predicted_classes,
    average="macro",
    zero_division=0,
)

weighted_f1 = f1_score(
    actual_classes,
    predicted_classes,
    average="weighted",
    zero_division=0,
)

print("\n" + "=" * 65)
print("PHASE 4 - FINAL TEST RESULTS")
print("=" * 65)

print("\nRegression:")
print(f"R2:   {r2:.4f}")
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")

print("\nClassification:")
print(f"Accuracy:   {accuracy:.4f}")
print(f"Macro F1:   {macro_f1:.4f}")
print(f"Weighted F1:{weighted_f1:.4f}")


# ============================================================
# 14. SAVE METRICS
# ============================================================

metrics = {
    "Model": "Dual-Head GNN",
    "Task": "Regression + Classification",
    "R2": float(r2),
    "MAE": float(mae),
    "RMSE": float(rmse),
    "Accuracy": float(accuracy),
    "Macro_F1": float(macro_f1),
    "Weighted_F1": float(weighted_f1),
    "Best_Validation_Loss": float(best_val_loss),
    "Training_Graphs": int(len(final_train_indices)),
    "Validation_Graphs": int(len(val_indices)),
    "Test_Graphs": int(len(test_indices)),
}

with open(
    RESULT_DIR / "phase4_gnn_metrics.json",
    "w",
) as f:
    json.dump(metrics, f, indent=4)

pd.DataFrame([metrics]).to_csv(
    RESULT_DIR / "phase4_gnn_metrics.csv",
    index=False,
)


# ============================================================
# 15. SAVE TEST PREDICTIONS
# ============================================================

test_metadata = metadata.iloc[test_indices].reset_index(drop=True)

predictions_df = pd.DataFrame({
    "row_index": test_metadata["row_index"],
    "smiles": test_metadata["smiles"],
    "actual_logS": actual_log_s,
    "predicted_logS": predicted_log_s,
    "actual_class": actual_classes,
    "predicted_class": predicted_classes,
    "actual_category": [
        class_names[int(x)] for x in actual_classes
    ],
    "predicted_category": [
        class_names[int(x)] for x in predicted_classes
    ],
})

predictions_df.to_csv(
    RESULT_DIR / "phase4_gnn_test_predictions.csv",
    index=False,
)


# ============================================================
# 16. SAVE CONFUSION MATRIX AND CLASSIFICATION REPORT
# ============================================================

cm = confusion_matrix(
    actual_classes,
    predicted_classes,
    labels=[0, 1, 2, 3],
)

cm_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names,
)

cm_df.to_csv(
    RESULT_DIR / "phase4_gnn_confusion_matrix.csv"
)

report = classification_report(
    actual_classes,
    predicted_classes,
    labels=[0, 1, 2, 3],
    target_names=class_names,
    zero_division=0,
)

with open(
    RESULT_DIR / "phase4_gnn_classification_report.txt",
    "w",
) as f:
    f.write(report)


# ============================================================
# 17. COMPLETION SUMMARY
# ============================================================

print("\nClassification report:")
print(report)

print("\nGenerated files:")
print("1. models/phase4_dual_head_gnn.pt")
print("2. results/phase4_training_history.csv")
print("3. results/phase4_gnn_metrics.csv")
print("4. results/phase4_gnn_metrics.json")
print("5. results/phase4_gnn_test_predictions.csv")
print("6. results/phase4_gnn_confusion_matrix.csv")
print("7. results/phase4_gnn_classification_report.txt")

print("\n" + "=" * 65)
print("PHASE 4 GNN IMPLEMENTATION COMPLETED")
print("=" * 65)
