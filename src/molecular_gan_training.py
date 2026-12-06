
"""
PHASE 5 - CONNECTED MOLECULAR GRAPH GAN
========================================

Connectivity-aware WGAN-GP for molecular graph generation.

Features:
1. Uses a scaffold-aware 80/10/10 train/validation/test split.
2. Learns variable molecular sizes.
3. Generates connected graph topologies using a spanning tree.
4. Generates symmetric bonds.
5. Allows additional bonds for ring formation.
6. Uses a valence regularization loss.
7. Uses valence-aware constrained decoding and RDKit validation.
8. Selects a best checkpoint using validation validity/diversity and evaluates the test split only after training.

NOTE:
A connected graph is not necessarily a chemically valid molecule.
RDKit sanitization remains the chemical-validity test.
"""

from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit

from rdkit import Chem


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

GRAPH_FILE = DATA_DIR / "graph_data.npz"
METADATA_FILE = DATA_DIR / "graph_metadata.csv"
SPLIT_FILE = RESULTS_DIR / "phase3_scaffold_split.csv"

DEVICE = torch.device("cpu")

SEED = 42

MAX_NODES = 55
LATENT_DIM = 64
HIDDEN_DIM = 64

BATCH_SIZE = 2
EPOCHS = 70
EARLY_STOPPING = False  # Train for all 70 epochs
EARLY_STOPPING_PATIENCE = 10  # Used only if EARLY_STOPPING is enabled
VALIDATION_SAMPLES = 96
COUNT_REG_BATCH_SIZE = 32
COUNT_DISTRIBUTION_LOSS_WEIGHT = 3.0

LEARNING_RATE = 0.00005
GRADIENT_PENALTY_WEIGHT = 2.0
CRITIC_STEPS = 2

VALENCE_LOSS_WEIGHT = 0.1
EXTRA_EDGE_LOSS_WEIGHT = 0.02

NUM_GENERATED = 500
GENERATION_BATCH_SIZE = 16

# Phase 2 atom order:
ATOM_NUMBERS = [1, 6, 7, 8, 9, 15, 16, 17, 35, 53]

# Phase 2 bond order:
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

NUM_ATOM_CLASSES = 11
NUM_BOND_CLASSES = 5
NUM_VALID_BONDS = 4

# Approximate maximum valences in the same atom order.
MAX_VALENCES = [
    1.0,  # H
    4.0,  # C
    3.0,  # N
    2.0,  # O
    1.0,  # F
    5.0,  # P
    6.0,  # S
    1.0,  # Cl
    1.0,  # Br
    1.0,  # I
    4.0,  # Unknown
]

# Approximate bond-order values.
BOND_ORDERS = [1.0, 2.0, 3.0, 1.5]


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(4)


# ============================================================
# 3. GENERATOR
# ============================================================

class ConnectedGraphGenerator(nn.Module):

    def __init__(self):
        super().__init__()

        self.trunk = nn.Sequential(
            nn.Linear(LATENT_DIM, 256),
            nn.LeakyReLU(0.2),

            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),

            nn.Linear(512, HIDDEN_DIM),
            nn.LeakyReLU(0.2),
        )

        self.count_head = nn.Linear(
            HIDDEN_DIM, MAX_NODES
        )

        self.atom_head = nn.Linear(
            HIDDEN_DIM,
            MAX_NODES * NUM_ATOM_CLASSES
        )

        self.parent_head = nn.Linear(
            HIDDEN_DIM,
            MAX_NODES * MAX_NODES
        )

        self.parent_bond_head = nn.Linear(
            HIDDEN_DIM,
            MAX_NODES * NUM_VALID_BONDS
        )

        self.extra_edge_head = nn.Linear(
            HIDDEN_DIM,
            MAX_NODES * MAX_NODES
        )

        self.extra_bond_head = nn.Linear(
            HIDDEN_DIM,
            MAX_NODES * MAX_NODES * NUM_VALID_BONDS
        )

    @staticmethod
    def sample_categories(logits, stochastic=True):

        if stochastic:
            return F.gumbel_softmax(
                logits,
                tau=1.0,
                hard=True,
                dim=-1
            )

        indices = logits.argmax(dim=-1)

        return F.one_hot(
            indices,
            num_classes=logits.shape[-1]
        ).float()

    def forward(self, z, stochastic=True):

        batch_size = z.shape[0]

        h = self.trunk(z)

        # ----------------------------------------------------
        # A. VARIABLE NUMBER OF ATOMS
        # ----------------------------------------------------

        count_logits = self.count_head(h)

        count_categories = self.sample_categories(
            count_logits,
            stochastic
        )

        count_values = torch.arange(
            1,
            MAX_NODES + 1,
            device=z.device,
            dtype=torch.float32
        )

        expected_count = (
            count_categories * count_values
        ).sum(dim=-1)

        positions = torch.arange(
            MAX_NODES,
            device=z.device
        ).float()

        if stochastic:

            soft_mask = torch.sigmoid(
                (
                    expected_count[:, None]
                    - positions[None, :]
                    - 0.5
                ) * 2.0
            )

            hard_mask = (
                positions[None, :]
                < expected_count.detach()[:, None]
            ).float()

            node_mask = (
                hard_mask
                + soft_mask
                - soft_mask.detach()
            )

        else:

            count_probabilities = F.softmax(
                count_logits,
                dim=-1
            )

            selected_count = (
                torch.multinomial(
                    count_probabilities,
                    num_samples=1
                ).squeeze(1) + 1
            )

            node_mask = (
                positions[None, :]
                < selected_count[:, None]
            ).float()

        # ----------------------------------------------------
        # B. ATOM CATEGORIES
        # ----------------------------------------------------

        atom_logits = self.atom_head(h).view(
            batch_size,
            MAX_NODES,
            NUM_ATOM_CLASSES
        )

        # Do not generate the unsupported unknown atom class.
        atom_logits = atom_logits.clone()
        atom_logits[..., -1] = -1e9

        atom_categories = self.sample_categories(
            atom_logits,
            stochastic
        )

        atom_features = (
            atom_categories
            * node_mask.unsqueeze(-1)
        )

        # ----------------------------------------------------
        # C. PARENT CONNECTIONS
        # ----------------------------------------------------
        # Every active atom after atom 0 chooses one earlier
        # atom as its parent. This creates a spanning tree.

        parent_logits = self.parent_head(h).view(
            batch_size,
            MAX_NODES,
            MAX_NODES
        )

        child_indices = torch.arange(
            MAX_NODES, device=z.device
        )[:, None]

        parent_indices = torch.arange(
            MAX_NODES, device=z.device
        )[None, :]

        allowed_parent = (
            parent_indices < child_indices
        ).unsqueeze(0)

        parent_logits = parent_logits.masked_fill(
            ~allowed_parent,
            -1e9
        )

        parent_choice = self.sample_categories(
            parent_logits,
            stochastic
        )

        child_mask = node_mask.unsqueeze(-1)
        parent_mask = node_mask.unsqueeze(1)

        parent_matrix = (
            parent_choice
            * child_mask
            * parent_mask
        )

        parent_matrix = (
            parent_matrix
            * allowed_parent.float()
        )

        # ----------------------------------------------------
        # D. PARENT BOND TYPES
        # ----------------------------------------------------

        parent_bond_logits = self.parent_bond_head(
            h
        ).view(
            batch_size,
            MAX_NODES,
            NUM_VALID_BONDS
        )

        parent_bond = self.sample_categories(
            parent_bond_logits,
            stochastic
        )

        # Parent bond type belongs to the child atom.
        directed_parent_bonds = (
            parent_matrix.unsqueeze(-1)
            * parent_bond.unsqueeze(2)
        )

        parent_bonds = (
            directed_parent_bonds
            + directed_parent_bonds.transpose(1, 2)
        )

        # ----------------------------------------------------
        # E. OPTIONAL EXTRA BONDS
        # ----------------------------------------------------
        # Additional bonds allow ring formation.

        extra_logits = self.extra_edge_head(h).view(
            batch_size,
            MAX_NODES,
            MAX_NODES
        )

        extra_logits = (
            extra_logits
            + extra_logits.transpose(1, 2)
        ) / 2.0

        extra_bond_logits = self.extra_bond_head(
            h
        ).view(
            batch_size,
            MAX_NODES,
            MAX_NODES,
            NUM_VALID_BONDS
        )

        extra_bond_logits = (
            extra_bond_logits
            + extra_bond_logits.transpose(1, 2)
        ) / 2.0

        if stochastic:

            binary_logits = torch.stack(
                [
                    torch.zeros_like(extra_logits),
                    extra_logits
                ],
                dim=-1
            )

            edge_binary = self.sample_categories(
                binary_logits,
                True
            )[..., 1]

            extra_bond = self.sample_categories(
                extra_bond_logits,
                True
            )

        else:

            edge_binary = (
                extra_logits > 0.0
            ).float()

            extra_bond = F.one_hot(
                extra_bond_logits.argmax(dim=-1),
                num_classes=NUM_VALID_BONDS
            ).float()

        upper_triangle = torch.triu(
            torch.ones(
                MAX_NODES,
                MAX_NODES,
                device=z.device
            ),
            diagonal=1
        ).unsqueeze(0)

        # Parent matrix is lower triangular.
        # Convert it into an undirected tree mask.
        tree_matrix = (
            parent_matrix
            + parent_matrix.transpose(1, 2)
        ).clamp(0.0, 1.0)

        tree_upper = torch.triu(
            tree_matrix,
            diagonal=1
        )

        available_extra = (
            upper_triangle
            * node_mask.unsqueeze(1)
            * node_mask.unsqueeze(2)
            * (1.0 - tree_upper)
        )

        extra_presence = (
            edge_binary
            * available_extra
        )

        extra_directed = (
            extra_presence.unsqueeze(-1)
            * extra_bond
        )

        extra_symmetric = (
            extra_directed
            + extra_directed.transpose(1, 2)
        )

        bond_features = (
            parent_bonds
            + extra_symmetric
        )

        # Append the unknown bond channel.
        unknown_channel = torch.zeros(
            batch_size,
            MAX_NODES,
            MAX_NODES,
            1,
            device=z.device
        )

        bond_features = torch.cat(
            [bond_features, unknown_channel],
            dim=-1
        )

        return (
            atom_features,
            bond_features,
            node_mask,
            extra_presence
        )


# ============================================================
# 4. GRAPH CRITIC
# ============================================================

class GraphCritic(nn.Module):

    def __init__(self):
        super().__init__()

        self.input_layer = nn.Linear(
            NUM_ATOM_CLASSES + 1,
            HIDDEN_DIM
        )

        self.message_layers = nn.ModuleList([
            nn.Linear(
                HIDDEN_DIM * (NUM_BOND_CLASSES + 1),
                HIDDEN_DIM
            ),

            nn.Linear(
                HIDDEN_DIM * (NUM_BOND_CLASSES + 1),
                HIDDEN_DIM
            )
        ])

        self.output_network = nn.Sequential(
            nn.Linear(HIDDEN_DIM * 2, 128),
            nn.LeakyReLU(0.2),

            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),

            nn.Linear(64, 1)
        )

    def forward(self, atoms, bonds):

        node_mask = atoms.sum(
            dim=-1,
            keepdim=True
        ).clamp(0.0, 1.0)

        node_input = torch.cat(
            [atoms, node_mask],
            dim=-1
        )

        h = F.leaky_relu(
            self.input_layer(node_input),
            negative_slope=0.2
        )

        for layer in self.message_layers:

            messages = []

            for bond_type in range(NUM_BOND_CLASSES):

                adjacency = bonds[..., bond_type]

                message = torch.bmm(
                    adjacency,
                    h
                )

                messages.append(message)

            h = torch.cat(
                [h] + messages,
                dim=-1
            )

            h = F.leaky_relu(
                layer(h),
                negative_slope=0.2
            )

            h = h * node_mask

        # Mean pooling.
        node_count = node_mask.sum(
            dim=1
        ).clamp(min=1.0)

        mean_pool = (
            h * node_mask
        ).sum(dim=1) / node_count

        # Max pooling.
        masked_h = h.masked_fill(
            node_mask == 0,
            -1e6
        )

        max_pool = masked_h.max(
            dim=1
        ).values

        no_nodes = (
            node_mask.sum(dim=1) == 0
        )

        max_pool = torch.where(
            no_nodes,
            torch.zeros_like(max_pool),
            max_pool
        )

        graph_embedding = torch.cat(
            [mean_pool, max_pool],
            dim=-1
        )

        return self.output_network(
            graph_embedding
        ).squeeze(-1)


# ============================================================
# 5. DATASET PREPARATION
# ============================================================

def load_training_graphs():
    """Create a deterministic scaffold-aware 80/10/10 split and tensors."""

    for path in [GRAPH_FILE, METADATA_FILE, SPLIT_FILE]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    graph_data = np.load(GRAPH_FILE)
    metadata = pd.read_csv(METADATA_FILE)
    scaffold_source = pd.read_csv(SPLIT_FILE)

    required_meta = {"graph_index", "row_index", "smiles"}
    if not required_meta.issubset(metadata.columns):
        raise ValueError(f"Graph metadata must contain {sorted(required_meta)}")
    if not {"row_index", "scaffold"}.issubset(scaffold_source.columns):
        raise ValueError("Phase 3 split file must contain row_index and scaffold columns.")

    metadata["row_index"] = metadata["row_index"].astype(int)
    scaffold_source["row_index"] = scaffold_source["row_index"].astype(int)
    scaffold_source = scaffold_source[["row_index", "scaffold"]].drop_duplicates("row_index")
    metadata = metadata.merge(scaffold_source, on="row_index", how="left", validate="one_to_one")

    if metadata["scaffold"].isna().any():
        missing = int(metadata["scaffold"].isna().sum())
        raise ValueError(f"Missing scaffold values for {missing} graph rows.")

    # Acyclic molecules often have an empty Murcko scaffold. Give each such
    # molecule its own group rather than putting every acyclic molecule together.
    def scaffold_group(row):
        scaffold = str(row["scaffold"]).strip()
        if scaffold and scaffold.lower() not in {"nan", "none"}:
            return "SCAFFOLD::" + scaffold
        mol = Chem.MolFromSmiles(str(row["smiles"]))
        canonical = Chem.MolToSmiles(mol, canonical=True) if mol is not None else str(row["smiles"])
        return "ACYCLIC::" + canonical

    metadata["split_group"] = metadata.apply(scaffold_group, axis=1)
    metadata = metadata.sort_values("graph_index").reset_index(drop=True)

    # First reserve 20% for validation + test, then split that equally.
    groups = metadata["split_group"].to_numpy()
    first_split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_idx, holdout_idx = next(first_split.split(metadata, groups=groups))

    holdout = metadata.iloc[holdout_idx].reset_index(drop=True)
    holdout_groups = holdout["split_group"].to_numpy()
    second_split = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED + 1)
    val_rel_idx, test_rel_idx = next(second_split.split(holdout, groups=holdout_groups))

    train_metadata = metadata.iloc[train_idx].copy().reset_index(drop=True)
    val_metadata = holdout.iloc[val_rel_idx].copy().reset_index(drop=True)
    test_metadata = holdout.iloc[test_rel_idx].copy().reset_index(drop=True)

    train_groups = set(train_metadata["split_group"])
    val_groups = set(val_metadata["split_group"])
    test_groups = set(test_metadata["split_group"])
    if train_groups & val_groups or train_groups & test_groups or val_groups & test_groups:
        raise RuntimeError("Scaffold leakage detected between data splits.")

    split_frames = []
    for frame, split_name in [
        (train_metadata, "train"),
        (val_metadata, "validation"),
        (test_metadata, "test"),
    ]:
        part = frame[["row_index", "scaffold", "split_group"]].copy()
        part["split"] = split_name
        split_frames.append(part)

    split_output = pd.concat(split_frames, ignore_index=True)
    split_output.to_csv(RESULTS_DIR / "phase5_scaffold_80_10_10_split.csv", index=False)

    node_features = graph_data["node_features"]
    edge_index = graph_data["edge_index"]
    edge_features = graph_data["edge_features"]
    graph_ptr = graph_data["graph_ptr"]
    edge_ptr = graph_data["edge_ptr"]

    if node_features.shape[1] != 28:
        raise ValueError("Expected 28 node features in graph_data.npz.")
    if edge_features.shape[1] != 7:
        raise ValueError("Expected 7 edge features in graph_data.npz.")

    def make_tensors(frame):
        all_atoms, all_bonds = [], []
        for _, row in frame.iterrows():
            graph_index = int(row["graph_index"])
            node_start, node_end = int(graph_ptr[graph_index]), int(graph_ptr[graph_index + 1])
            edge_start, edge_end = int(edge_ptr[graph_index]), int(edge_ptr[graph_index + 1])
            n_nodes = node_end - node_start
            if not 1 <= n_nodes <= MAX_NODES:
                raise ValueError(f"Unsupported atom count in graph {graph_index}: {n_nodes}")

            atoms = np.zeros((MAX_NODES, NUM_ATOM_CLASSES), dtype=np.float32)
            bonds = np.zeros((MAX_NODES, MAX_NODES, NUM_BOND_CLASSES), dtype=np.float32)
            local_nodes = node_features[node_start:node_end]
            atom_categories = local_nodes[:, :NUM_ATOM_CLASSES]
            if not np.allclose(atom_categories.sum(axis=1), 1.0):
                raise ValueError(f"Invalid atom encoding in graph {graph_index}.")
            atoms[:n_nodes] = atom_categories

            local_edges = edge_index[:, edge_start:edge_end].copy() - node_start
            local_edge_features = edge_features[edge_start:edge_end]
            for k in range(local_edges.shape[1]):
                u, v = int(local_edges[0, k]), int(local_edges[1, k])
                if not (0 <= u < n_nodes and 0 <= v < n_nodes):
                    raise ValueError(f"Invalid edge in graph {graph_index}.")
                bond_category = int(np.argmax(local_edge_features[k, :NUM_BOND_CLASSES]))
                bonds[u, v, bond_category] = 1.0

            if not np.allclose(bonds, bonds.transpose(1, 0, 2)):
                raise ValueError(f"Asymmetric bond matrix in graph {graph_index}.")
            all_atoms.append(atoms)
            all_bonds.append(bonds)

        return (
            torch.tensor(np.stack(all_atoms), dtype=torch.float32, device=DEVICE),
            torch.tensor(np.stack(all_bonds), dtype=torch.float32, device=DEVICE),
        )

    train_atoms, train_bonds = make_tensors(train_metadata)
    val_atoms, val_bonds = make_tensors(val_metadata)

    print("\nScaffold-aware data split")
    print("-------------------------")
    total = len(metadata)
    for label, frame in [("Train", train_metadata), ("Validation", val_metadata), ("Test", test_metadata)]:
        print(f"{label:10s}: {len(frame):4d} graphs ({len(frame) / total:.1%})")
    print("Train atom tensor:", tuple(train_atoms.shape))
    print("Validation atom tensor:", tuple(val_atoms.shape))
    print("Scaffold overlap: none")
    print("Saved: results/phase5_scaffold_80_10_10_split.csv")

    train_counts = (train_atoms.sum(dim=-1) > 0.5).sum(dim=1)
    print("Training atom-count range:", int(train_counts.min()), "to", int(train_counts.max()))
    print("Mean training atom count:", round(float(train_counts.float().mean()), 2))

    return train_atoms, train_bonds, val_atoms, val_bonds, train_metadata, val_metadata, test_metadata


# ============================================================
# 6. VALENCE REGULARIZATION
# ============================================================

def calculate_valence_penalty(
    atoms,
    bonds
):

    atom_limits = torch.tensor(
        MAX_VALENCES,
        dtype=torch.float32,
        device=DEVICE
    )

    bond_orders = torch.tensor(
        BOND_ORDERS + [0.0],
        dtype=torch.float32,
        device=DEVICE
    )

    # Expected maximum valence for each atom.
    limits = torch.matmul(
        atoms,
        atom_limits
    )

    # Bond order contributed by each neighbor.
    weighted_bonds = (
        bonds
        * bond_orders.view(1, 1, 1, -1)
    )

    atom_valence = weighted_bonds.sum(
        dim=-1
    ).sum(dim=-1)

    excess = F.relu(
        atom_valence - limits
    )

    active_mask = (
        atoms.sum(dim=-1) > 0
    ).float()

    penalty = (
        excess.square() * active_mask
    ).sum() / active_mask.sum().clamp(min=1.0)

    return penalty


# ============================================================
# 7. WGAN-GP GRADIENT PENALTY
# ============================================================

def calculate_gradient_penalty(
    critic,
    real_atoms,
    real_bonds,
    fake_atoms,
    fake_bonds
):

    batch_size = real_atoms.shape[0]

    alpha_atoms = torch.rand(
        batch_size, 1, 1,
        device=DEVICE
    )

    alpha_bonds = torch.rand(
        batch_size, 1, 1, 1,
        device=DEVICE
    )

    # Detach real and generated tensors to avoid retaining previous computation graphs
    real_atoms = real_atoms.detach()
    fake_atoms = fake_atoms.detach()
    real_bonds = real_bonds.detach()
    fake_bonds = fake_bonds.detach()

    interpolated_atoms = (
        alpha_atoms * real_atoms
        + (1.0 - alpha_atoms) * fake_atoms
    ).requires_grad_(True)

    interpolated_bonds = (
        alpha_bonds * real_bonds
        + (1.0 - alpha_bonds) * fake_bonds
    ).requires_grad_(True)

    scores = critic(
        interpolated_atoms,
        interpolated_bonds
    )

    gradients = torch.autograd.grad(
        outputs=scores.sum(),
        inputs=[
            interpolated_atoms,
            interpolated_bonds
        ],
        create_graph=True,
        retain_graph=True
    )

    atom_gradients = gradients[0].reshape(
        batch_size, -1
    )

    bond_gradients = gradients[1].reshape(
        batch_size, -1
    )

    combined_gradients = torch.cat(
        [
            atom_gradients,
            bond_gradients
        ],
        dim=1
    )

    gradient_norm = combined_gradients.norm(
        2,
        dim=1
    )

    return (
        (gradient_norm - 1.0).square()
    ).mean()


# ============================================================
# 8. TRAINING
# ============================================================

def train_gan(
    real_atoms,
    real_bonds,
    val_metadata,
):
    generator = ConnectedGraphGenerator().to(DEVICE)
    critic = GraphCritic().to(DEVICE)

    optimizer_g = torch.optim.Adam(generator.parameters(), lr=LEARNING_RATE, betas=(0.0, 0.9))
    optimizer_c = torch.optim.Adam(critic.parameters(), lr=LEARNING_RATE, betas=(0.0, 0.9))

    dataset_size = real_atoms.shape[0]
    history = []
    best_score = -float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    best_metrics = {}

    real_counts = (real_atoms.sum(dim=-1) > 0.5).sum(dim=1).long()
    count_hist = torch.bincount(real_counts - 1, minlength=MAX_NODES).float()
    real_count_distribution = (count_hist / count_hist.sum().clamp(min=1.0)).detach()

    val_atom_counts = val_metadata["num_nodes"].astype(int).to_numpy()
    validation_noise = torch.randn(VALIDATION_SAMPLES, LATENT_DIM, device=DEVICE)

    print("\nStarting connected GAN training")
    print("--------------------------------")
    print("Device:", DEVICE)
    print("Maximum epochs:", EPOCHS)
    print("Early stopping:", "enabled" if EARLY_STOPPING else "disabled (all epochs will run)")
    if EARLY_STOPPING:
        print("Early-stopping patience:", EARLY_STOPPING_PATIENCE)
    print("Batch size:", BATCH_SIZE)
    print("Critic steps:", CRITIC_STEPS)
    print("Validation generation samples:", VALIDATION_SAMPLES)

    for epoch in range(1, EPOCHS + 1):
        generator.train()
        critic.train()
        permutation = torch.randperm(dataset_size, device=DEVICE)
        epoch_c, epoch_g, epoch_gp = [], [], []
        epoch_atoms, epoch_valence, epoch_count_kl = [], [], []

        for start_idx in range(0, dataset_size, BATCH_SIZE):
            indices = permutation[start_idx:start_idx + BATCH_SIZE]
            real_a, real_b = real_atoms[indices], real_bonds[indices]
            batch_size = len(indices)

            for _ in range(CRITIC_STEPS):
                optimizer_c.zero_grad(set_to_none=True)
                noise = torch.randn(batch_size, LATENT_DIM, device=DEVICE)
                with torch.no_grad():
                    fake_a, fake_b, _, _ = generator(noise, stochastic=True)
                real_scores = critic(real_a, real_b)
                fake_scores = critic(fake_a, fake_b)
                gp = calculate_gradient_penalty(critic, real_a, real_b, fake_a, fake_b)
                critic_loss = fake_scores.mean() - real_scores.mean() + GRADIENT_PENALTY_WEIGHT * gp
                critic_loss.backward()
                optimizer_c.step()

            optimizer_g.zero_grad(set_to_none=True)
            noise = torch.randn(batch_size, LATENT_DIM, device=DEVICE)
            generated_a, generated_b, node_mask, extra_edges = generator(noise, stochastic=True)

            for parameter in critic.parameters():
                parameter.requires_grad_(False)
            generated_scores = critic(generated_a, generated_b)
            adversarial_loss = -generated_scores.mean()
            valence_penalty = calculate_valence_penalty(generated_a, generated_b)
            extra_edge_penalty = extra_edges.sum(dim=(1, 2)).mean() / node_mask.sum(dim=1).mean().clamp(min=1.0)

            # Auxiliary count-distribution regularization. This changes the
            # training objective, not the generator/critic architecture.
            count_noise = torch.randn(COUNT_REG_BATCH_SIZE, LATENT_DIM, device=DEVICE)
            count_logits = generator.count_head(generator.trunk(count_noise))
            generated_count_distribution = F.softmax(count_logits, dim=-1).mean(dim=0)
            count_distribution_loss = F.kl_div(
                torch.log(generated_count_distribution.clamp(min=1e-8)),
                real_count_distribution,
                reduction="sum",
            )

            generator_loss = (
                adversarial_loss
                + VALENCE_LOSS_WEIGHT * valence_penalty
                + EXTRA_EDGE_LOSS_WEIGHT * extra_edge_penalty
                + COUNT_DISTRIBUTION_LOSS_WEIGHT * count_distribution_loss
            )
            generator_loss.backward()
            optimizer_g.step()
            for parameter in critic.parameters():
                parameter.requires_grad_(True)

            epoch_c.append(float(critic_loss.item()))
            epoch_g.append(float(generator_loss.item()))
            epoch_gp.append(float(gp.item()))
            epoch_atoms.append(float(node_mask.sum(dim=1).mean().item()))
            epoch_valence.append(float(valence_penalty.item()))
            epoch_count_kl.append(float(count_distribution_loss.item()))

        # Select checkpoints by actual RDKit validity/diversity on fixed
        # validation latents, not by training loss alone.
        val_metrics = evaluate_generator_samples(
            generator,
            validation_noise,
            target_atom_counts=val_atom_counts,
            seed=SEED + epoch,
        )
        val_score = val_metrics["selection_score"]

        record = {
            "epoch": epoch,
            "critic_loss": float(np.mean(epoch_c)),
            "generator_loss": float(np.mean(epoch_g)),
            "gradient_penalty": float(np.mean(epoch_gp)),
            "generated_mean_atoms": float(np.mean(epoch_atoms)),
            "valence_penalty": float(np.mean(epoch_valence)),
            "count_distribution_loss": float(np.mean(epoch_count_kl)),
            "validation_validity_rate": val_metrics["validity_rate"],
            "validation_uniqueness_rate": val_metrics["uniqueness_rate"],
            "validation_connected_rate": val_metrics["connected_rate"],
            "validation_mean_atoms": val_metrics["mean_atoms"],
            "validation_selection_score": val_score,
        }
        history.append(record)

        if val_score > best_score + 1e-6:
            best_score = val_score
            best_epoch = epoch
            best_metrics = val_metrics.copy()
            epochs_without_improvement = 0
            torch.save(
                {
                    "generator_state_dict": generator.state_dict(),
                    "critic_state_dict": critic.state_dict(),
                    "epoch": epoch,
                    "validation_score": best_score,
                    "validation_metrics": best_metrics,
                    "latent_dim": LATENT_DIM,
                    "max_nodes": MAX_NODES,
                    "atom_numbers": ATOM_NUMBERS,
                    "seed": SEED,
                    "architecture": "ConnectedGraphGenerator + GraphCritic (unchanged)",
                },
                MODELS_DIR / "phase5_connected_molecular_gan_best.pt",
            )
        else:
            epochs_without_improvement += 1

        # Print validation and training metrics after every epoch.
        print(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"Critic: {record['critic_loss']:.4f} | "
            f"Generator: {record['generator_loss']:.4f} | "
            f"GP: {record['gradient_penalty']:.4f} | "
            f"Mean atoms: {record['generated_mean_atoms']:.2f} | "
            f"Valence: {record['valence_penalty']:.4f} | "
            f"Count KL: {record['count_distribution_loss']:.4f} | "
            f"Val validity: {record['validation_validity_rate']:.3f} | "
            f"Val unique: {record['validation_uniqueness_rate']:.3f} | "
            f"Score: {val_score:.4f}"
        )

        if EARLY_STOPPING and epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
            break

    history_df = pd.DataFrame(history)
    history_df.to_csv(RESULTS_DIR / "phase5_v2_training_history.csv", index=False)

    # Save the final epoch independently, then restore the best validation model.
    torch.save(
        {
            "generator_state_dict": generator.state_dict(),
            "critic_state_dict": critic.state_dict(),
            "epoch": int(history_df["epoch"].iloc[-1]),
            "latent_dim": LATENT_DIM,
            "max_nodes": MAX_NODES,
            "atom_numbers": ATOM_NUMBERS,
            "seed": SEED,
        },
        MODELS_DIR / "phase5_connected_molecular_gan_last.pt",
    )

    best_checkpoint = torch.load(
        MODELS_DIR / "phase5_connected_molecular_gan_best.pt",
        map_location=DEVICE,
        weights_only=False,
    )
    generator.load_state_dict(best_checkpoint["generator_state_dict"])
    critic.load_state_dict(best_checkpoint["critic_state_dict"])
    generator.eval()

    with open(RESULTS_DIR / "phase5_v2_best_checkpoint_report.json", "w", encoding="utf-8") as file:
        json.dump(
            {
                "best_epoch": best_epoch,
                "best_validation_score": best_score,
                "best_validation_metrics": best_metrics,
                "epochs_completed": int(history_df["epoch"].iloc[-1]),
                "early_stopping_patience": EARLY_STOPPING_PATIENCE,
                "split": "80/10/10 scaffold-aware",
            },
            file,
            indent=4,
        )

    print("\nTraining finished.")
    print("Best epoch:", best_epoch)
    print("Best validation score:", round(best_score, 4))
    print("Best checkpoint: models/phase5_connected_molecular_gan_best.pt")
    print("Last checkpoint: models/phase5_connected_molecular_gan_last.pt")

    return generator, history_df


# ============================================================
# 9. RDKit GRAPH DECODING
# ============================================================

def decode_generated_graph(atom_features, bond_features):
    """Decode a graph with valence-aware bond selection.

    The trained generator/critic are unchanged. During decoding, aromatic
    predictions are represented as single bonds (no unsupported aromatic
    atom flags), tree connectivity is retained, and optional bonds are added
    only when both endpoint valence budgets permit them.
    """
    active_indices = np.where(atom_features.sum(axis=1) > 0.5)[0]
    if len(active_indices) == 0:
        raise ValueError("No atoms generated.")

    atom_categories = {}
    atomic_numbers = {}
    remaining_valence = {}
    rw_mol = Chem.RWMol()
    old_to_new = {}

    for old_idx in active_indices:
        category = int(np.argmax(atom_features[old_idx]))
        if category >= len(ATOM_NUMBERS) - 1:
            raise ValueError("Unsupported atom category generated.")
        atomic_number = int(ATOM_NUMBERS[category])
        atom = Chem.Atom(atomic_number)
        new_idx = rw_mol.AddAtom(atom)
        old_to_new[int(old_idx)] = new_idx
        atom_categories[int(old_idx)] = category
        atomic_numbers[int(old_idx)] = atomic_number
        remaining_valence[int(old_idx)] = float(MAX_VALENCES[category])

    # Collect predicted undirected edges.
    edge_map = {}
    adjacency = {int(i): [] for i in active_indices}
    for pos, old_i in enumerate(active_indices):
        for old_j in active_indices[pos + 1:]:
            vector = bond_features[old_i, old_j, :NUM_VALID_BONDS]
            if float(vector.sum()) < 0.5:
                continue
            category = int(np.argmax(vector))
            edge_map[(int(old_i), int(old_j))] = category
            adjacency[int(old_i)].append(int(old_j))
            adjacency[int(old_j)].append(int(old_i))

    # Recover a spanning tree from the generated connected graph.
    root = int(active_indices[0])
    visited = {root}
    queue = [root]
    tree_edges = []
    while queue:
        current = queue.pop(0)
        for neighbor in sorted(adjacency[current]):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
                tree_edges.append((current, neighbor, edge_map[tuple(sorted((current, neighbor))) ]))

    if len(visited) != len(active_indices):
        raise ValueError("Generated graph topology is disconnected.")

    tree_keys = {tuple(sorted((u, v))) for u, v, _ in tree_edges}
    added_edges = set()

    def bond_choice(category, capacity):
        # Aromatic class is deliberately converted to a non-aromatic single
        # bond. This avoids marking isolated/non-ring atoms aromatic.
        if category == 3:
            desired = 1.0
        else:
            desired = float(BOND_ORDERS[category])
        allowed = [order for order in (3.0, 2.0, 1.0) if order <= capacity + 1e-6]
        if not allowed:
            return None
        selected = desired if desired in allowed else max(allowed)
        if selected == 3.0:
            return Chem.rdchem.BondType.TRIPLE, 3.0
        if selected == 2.0:
            return Chem.rdchem.BondType.DOUBLE, 2.0
        return Chem.rdchem.BondType.SINGLE, 1.0

    def add_legal_bond(old_u, old_v, category, is_tree=False):
        if old_u == old_v:
            return False
        key = tuple(sorted((int(old_u), int(old_v))))
        if key in added_edges:
            return True

        capacity = min(remaining_valence[old_u], remaining_valence[old_v])
        choice = bond_choice(category, capacity)
        if choice is None and is_tree:
            # Reattach a tree child to another already-connected atom with
            # available valence; this preserves a single connected molecule.
            return False
        if choice is None:
            return False

        bond_type, order = choice
        rw_mol.AddBond(old_to_new[old_u], old_to_new[old_v], bond_type)
        remaining_valence[old_u] -= order
        remaining_valence[old_v] -= order
        added_edges.add(key)
        return True

    # Add spanning-tree edges in BFS order. If the proposed parent is full,
    # reconnect the child to another already connected atom with free valence.
    connected_old = {root}
    for parent, child, category in tree_edges:
        success = add_legal_bond(parent, child, category, is_tree=True)
        if not success:
            alternatives = sorted(
                [idx for idx in connected_old if remaining_valence[idx] >= 1.0 and remaining_valence[child] >= 1.0],
                key=lambda idx: (-remaining_valence[idx], idx),
            )
            reconnected = False
            for alternative in alternatives:
                if add_legal_bond(alternative, child, 0, is_tree=True):
                    reconnected = True
                    break
            if not reconnected:
                raise ValueError("Could not satisfy valence while preserving connectivity.")
        connected_old.add(child)

    # Optional/ring edges are lower priority and are added only if legal.
    optional_edges = []
    for (u, v), category in edge_map.items():
        if (u, v) not in tree_keys:
            optional_edges.append((u, v, category))
    optional_edges.sort(key=lambda item: (item[2] == 3, item[2], item[0], item[1]))
    for u, v, category in optional_edges:
        add_legal_bond(u, v, category, is_tree=False)

    mol = rw_mol.GetMol()
    Chem.SanitizeMol(mol)
    smiles = Chem.MolToSmiles(mol, canonical=True)
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Decoded molecule is not connected.")
    return mol, smiles


def evaluate_generator_samples(generator, noise, target_atom_counts, seed):
    generator.eval()
    rng_state = torch.get_rng_state()
    torch.manual_seed(seed)
    valid_smiles = []
    atom_counts = []
    connected_count = 0
    total = int(noise.shape[0])

    with torch.no_grad():
        for start_idx in range(0, total, GENERATION_BATCH_SIZE):
            z = noise[start_idx:start_idx + GENERATION_BATCH_SIZE]
            atom_batch, bond_batch, _, _ = generator(z, stochastic=False)
            atom_batch = atom_batch.cpu().numpy()
            bond_batch = bond_batch.cpu().numpy()
            for i in range(len(atom_batch)):
                atom_count = int((atom_batch[i].sum(axis=1) > 0.5).sum())
                atom_counts.append(atom_count)
                try:
                    mol, smiles = decode_generated_graph(atom_batch[i], bond_batch[i])
                    valid_smiles.append(smiles)
                    if len(Chem.GetMolFrags(mol)) == 1:
                        connected_count += 1
                except Exception:
                    pass

    valid_count = len(valid_smiles)
    unique_count = len(set(valid_smiles))
    validity_rate = valid_count / max(total, 1)
    uniqueness_rate = unique_count / max(valid_count, 1)
    connected_rate = connected_count / max(valid_count, 1)
    mean_atoms = float(np.mean([Chem.MolFromSmiles(s).GetNumAtoms() for s in valid_smiles])) if valid_smiles else 0.0
    target_hist = np.bincount(
        np.clip(np.asarray(target_atom_counts, dtype=int), 1, MAX_NODES) - 1,
        minlength=MAX_NODES,
    ).astype(np.float64)
    generated_hist = np.bincount(
        np.clip(np.asarray(atom_counts, dtype=int), 1, MAX_NODES) - 1,
        minlength=MAX_NODES,
    ).astype(np.float64)
    target_prob = target_hist / max(target_hist.sum(), 1.0)
    generated_prob = generated_hist / max(generated_hist.sum(), 1.0)
    midpoint = 0.5 * (target_prob + generated_prob)
    eps = 1e-12
    js_divergence = 0.5 * np.sum(target_prob * np.log((target_prob + eps) / (midpoint + eps)))
    js_divergence += 0.5 * np.sum(generated_prob * np.log((generated_prob + eps) / (midpoint + eps)))
    size_distribution_similarity = float(np.exp(-js_divergence))
    size_match = float(np.exp(-abs(mean_atoms - float(np.mean(target_atom_counts))) / max(float(np.mean(target_atom_counts)), 1.0))) if valid_smiles else 0.0
    selection_score = (
        0.60 * validity_rate
        + 0.20 * uniqueness_rate
        + 0.10 * connected_rate
        + 0.10 * size_distribution_similarity
    )
    torch.set_rng_state(rng_state)

    return {
        "samples": total,
        "valid_samples": valid_count,
        "validity_rate": float(validity_rate),
        "unique_valid_samples": unique_count,
        "uniqueness_rate": float(uniqueness_rate),
        "connected_rate": float(connected_rate),
        "mean_atoms": float(mean_atoms),
        "size_match_score": float(size_match),
        "size_distribution_similarity": float(size_distribution_similarity),
        "size_distribution_js_divergence": float(js_divergence),
        "selection_score": float(selection_score),
    }


# ============================================================
# 10. CANONICAL SMILES SETS
# ============================================================

def canonical_smiles_set(smiles_values):

    result = set()

    for smiles in smiles_values:

        mol = Chem.MolFromSmiles(
            str(smiles)
        )

        if mol is not None:

            result.add(
                Chem.MolToSmiles(
                    mol,
                    canonical=True
                )
            )

    return result


# ============================================================
# 11. MOLECULE GENERATION AND EVALUATION
# ============================================================

def generate_molecules(generator, train_metadata, val_metadata, test_metadata):
    generator.eval()
    generated_records = []
    print("\nGenerating molecules from the best validation checkpoint...")
    print("Requested samples:", NUM_GENERATED)

    with torch.no_grad():
        while len(generated_records) < NUM_GENERATED:
            batch_size = min(GENERATION_BATCH_SIZE, NUM_GENERATED - len(generated_records))
            noise = torch.randn(batch_size, LATENT_DIM, device=DEVICE)
            atom_batch, bond_batch, _, _ = generator(noise, stochastic=False)
            atom_batch = atom_batch.cpu().numpy()
            bond_batch = bond_batch.cpu().numpy()

            for i in range(batch_size):
                record = {
                    "sample_id": len(generated_records) + 1,
                    "valid": False,
                    "connected": False,
                    "num_atoms": int((atom_batch[i].sum(axis=1) > 0.5).sum()),
                    "canonical_smiles": "",
                    "failure_reason": "",
                }
                try:
                    mol, smiles = decode_generated_graph(atom_batch[i], bond_batch[i])
                    record["valid"] = True
                    record["connected"] = len(Chem.GetMolFrags(mol)) == 1
                    record["num_atoms"] = int(mol.GetNumAtoms())
                    record["canonical_smiles"] = smiles
                except Exception as error:
                    record["failure_reason"] = str(error).replace("\n", " ")[:300]
                generated_records.append(record)
            print(f"Generated: {len(generated_records)}/{NUM_GENERATED}", end="\r")

    print("\nGeneration completed.")
    generated_df = pd.DataFrame(generated_records)

    train_smiles = canonical_smiles_set(train_metadata["smiles"])
    val_smiles = canonical_smiles_set(val_metadata["smiles"])
    test_smiles = canonical_smiles_set(test_metadata["smiles"])
    generated_df["unique_generated"] = False
    generated_df["novel_vs_train"] = False
    generated_df["novel_vs_validation"] = False
    generated_df["novel_vs_test"] = False

    seen = set()
    for idx, row in generated_df[generated_df["valid"]].iterrows():
        smiles = row["canonical_smiles"]
        generated_df.at[idx, "unique_generated"] = smiles not in seen
        generated_df.at[idx, "novel_vs_train"] = smiles not in train_smiles
        generated_df.at[idx, "novel_vs_validation"] = smiles not in val_smiles
        generated_df.at[idx, "novel_vs_test"] = smiles not in test_smiles
        seen.add(smiles)

    generated_df.to_csv(RESULTS_DIR / "phase5_v2_generated_molecules.csv", index=False)
    unique_valid = generated_df[generated_df["valid"] & generated_df["unique_generated"]].copy()
    unique_valid.to_csv(RESULTS_DIR / "phase5_v2_unique_valid_molecules.csv", index=False)

    valid_df = generated_df[generated_df["valid"]]
    connected_df = valid_df[valid_df["connected"]]
    unique_connected = connected_df[connected_df["unique_generated"]]
    valid_count = len(valid_df)

    summary = {
        "requested_samples": int(NUM_GENERATED),
        "valid_samples": int(valid_count),
        "validity_rate": float(valid_count / NUM_GENERATED),
        "connected_valid_samples": int(len(connected_df)),
        "connected_rate_among_valid": float(len(connected_df) / valid_count) if valid_count else 0.0,
        "unique_valid_molecules": int(len(unique_valid)),
        "uniqueness_rate_among_valid": float(len(unique_valid) / valid_count) if valid_count else 0.0,
        "unique_connected_molecules": int(len(unique_connected)),
        "novel_unique_connected_vs_train": int(unique_connected["novel_vs_train"].sum()) if len(unique_connected) else 0,
        "novelty_rate_vs_train_among_unique_connected": float(unique_connected["novel_vs_train"].mean()) if len(unique_connected) else 0.0,
        "novel_unique_connected_vs_validation": int(unique_connected["novel_vs_validation"].sum()) if len(unique_connected) else 0,
        "novel_unique_connected_vs_test": int(unique_connected["novel_vs_test"].sum()) if len(unique_connected) else 0,
        "mean_atoms_valid": float(valid_df["num_atoms"].mean()) if valid_count else 0.0,
        "median_atoms_valid": float(valid_df["num_atoms"].median()) if valid_count else 0.0,
    }

    with open(RESULTS_DIR / "phase5_v2_generation_report.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nGeneration evaluation")
    print("---------------------")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print("\nSaved: phase5_v2_generated_molecules.csv, phase5_v2_unique_valid_molecules.csv, phase5_v2_generation_report.json")
    return generated_df, summary


# ============================================================
# 12. MAIN
# ============================================================

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("PHASE 5 V2 - CONNECTED MOLECULAR GRAPH GAN")
    print("=" * 68)
    print("Device:", DEVICE)
    print("Architecture: existing ConnectedGraphGenerator + GraphCritic")

    (
        train_atoms,
        train_bonds,
        val_atoms,
        val_bonds,
        train_metadata,
        val_metadata,
        test_metadata,
    ) = load_training_graphs()

    generator, history = train_gan(train_atoms, train_bonds, val_metadata)
    generated_df, summary = generate_molecules(
        generator,
        train_metadata,
        val_metadata,
        test_metadata,
    )

    print("\n" + "=" * 68)
    print("PHASE 5 V2 FINISHED")
    print("=" * 68)
    print("Training used only the 80% training split.")
    print("Validation selected the best checkpoint; test data was not used for training or checkpoint selection.")
    print("The original generator and critic layer architecture were preserved.")
    print("Best checkpoint: models/phase5_connected_molecular_gan_best.pt")


if __name__ == "__main__":
    main()
