
"""
PHASE 5 - CONNECTED MOLECULAR GRAPH GAN
========================================

Connectivity-aware WGAN-GP for molecular graph generation.

Features:
1. Trains only on the Phase 3 training split.
2. Learns variable molecular sizes.
3. Generates connected graph topologies using a spanning tree.
4. Generates symmetric bonds.
5. Allows additional bonds for ring formation.
6. Uses a valence regularization loss.
7. Validates generated structures with RDKit.
8. Evaluates validity, connectivity, uniqueness and novelty.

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
EPOCHS = 100

LEARNING_RATE = 0.00005
GRADIENT_PENALTY_WEIGHT = 2.0
CRITIC_STEPS = 2

VALENCE_LOSS_WEIGHT = 0.1
EXTRA_EDGE_LOSS_WEIGHT = 0.02

COUNT_REG_BATCH_SIZE = 32
COUNT_DISTRIBUTION_LOSS_WEIGHT = 3.0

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
            # Sample atom counts from the learned probability distribution.
            # This allows generated molecules to have different sizes.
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

    for path in [
        GRAPH_FILE,
        METADATA_FILE,
        SPLIT_FILE
    ]:

        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    graph_data = np.load(GRAPH_FILE)

    metadata = pd.read_csv(
        METADATA_FILE
    )

    split_df = pd.read_csv(
        SPLIT_FILE
    )

    if not {"row_index", "split"}.issubset(
        split_df.columns
    ):
        raise ValueError(
            "Split file must contain row_index and split."
        )

    train_rows = set(
        split_df.loc[
            split_df["split"].astype(str).str.strip()
            == "train",
            "row_index"
        ].astype(int)
    )

    test_rows = set(
        split_df.loc[
            split_df["split"].astype(str).str.strip()
            == "test",
            "row_index"
        ].astype(int)
    )

    if train_rows.intersection(test_rows):
        raise ValueError(
            "Train/test row overlap detected."
        )

    node_features = graph_data["node_features"]
    edge_index = graph_data["edge_index"]
    edge_features = graph_data["edge_features"]

    graph_ptr = graph_data["graph_ptr"]
    edge_ptr = graph_data["edge_ptr"]

    if node_features.shape[1] != 28:
        raise ValueError(
            "Expected 28 node features."
        )

    if edge_features.shape[1] != 7:
        raise ValueError(
            "Expected 7 edge features."
        )

    train_metadata = metadata[
        metadata["row_index"].astype(int).isin(train_rows)
    ].copy()

    test_metadata = metadata[
        metadata["row_index"].astype(int).isin(test_rows)
    ].copy()

    if len(train_metadata) != len(train_rows):
        raise ValueError(
            "Could not align all training graphs."
        )

    if len(test_metadata) != len(test_rows):
        raise ValueError(
            "Could not align all test graphs."
        )

    train_metadata = train_metadata.sort_values(
        "graph_index"
    ).reset_index(drop=True)

    all_atoms = []
    all_bonds = []

    for _, row in train_metadata.iterrows():

        graph_index = int(row["graph_index"])

        node_start = int(graph_ptr[graph_index])
        node_end = int(graph_ptr[graph_index + 1])

        edge_start = int(edge_ptr[graph_index])
        edge_end = int(edge_ptr[graph_index + 1])

        number_of_nodes = (
            node_end - node_start
        )

        if not 1 <= number_of_nodes <= MAX_NODES:
            raise ValueError(
                f"Unsupported atom count in graph {graph_index}."
            )

        atoms = np.zeros(
            (MAX_NODES, NUM_ATOM_CLASSES),
            dtype=np.float32
        )

        bonds = np.zeros(
            (
                MAX_NODES,
                MAX_NODES,
                NUM_BOND_CLASSES
            ),
            dtype=np.float32
        )

        local_nodes = node_features[
            node_start:node_end
        ]

        atom_categories = local_nodes[:, :11]

        if not np.allclose(
            atom_categories.sum(axis=1),
            1.0
        ):
            raise ValueError(
                f"Invalid atom encoding in graph {graph_index}."
            )

        atoms[:number_of_nodes] = atom_categories

        local_edges = edge_index[
            :,
            edge_start:edge_end
        ].copy()

        local_edges -= node_start

        local_edge_features = edge_features[
            edge_start:edge_end
        ]

        for edge_position in range(
            local_edges.shape[1]
        ):

            source = int(
                local_edges[0, edge_position]
            )

            destination = int(
                local_edges[1, edge_position]
            )

            if not (
                0 <= source < number_of_nodes
                and 0 <= destination < number_of_nodes
            ):
                raise ValueError(
                    f"Invalid edge in graph {graph_index}."
                )

            bond_category = int(
                np.argmax(
                    local_edge_features[
                        edge_position, :5
                    ]
                )
            )

            bonds[
                source,
                destination,
                bond_category
            ] = 1.0

        if not np.allclose(
            bonds,
            bonds.transpose(1, 0, 2)
        ):
            raise ValueError(
                f"Asymmetric bond matrix in graph {graph_index}."
            )

        all_atoms.append(atoms)
        all_bonds.append(bonds)

    atoms_tensor = torch.tensor(
        np.stack(all_atoms),
        dtype=torch.float32,
        device=DEVICE
    )

    bonds_tensor = torch.tensor(
        np.stack(all_bonds),
        dtype=torch.float32,
        device=DEVICE
    )

    print("\nTraining data loaded")
    print("--------------------")
    print("Training graphs:", len(train_metadata))
    print("Test graphs excluded:", len(test_metadata))
    print("Atom tensor:", tuple(atoms_tensor.shape))
    print("Bond tensor:", tuple(bonds_tensor.shape))

    counts = (
        atoms_tensor.sum(dim=-1) > 0
    ).sum(dim=1)

    print(
        "Atom-count range:",
        int(counts.min()),
        "to",
        int(counts.max())
    )

    print(
        "Mean training atom count:",
        round(float(counts.float().mean()), 2)
    )

    return (
        atoms_tensor,
        bonds_tensor,
        train_metadata,
        test_metadata
    )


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
    real_bonds
):

    generator = ConnectedGraphGenerator().to(
        DEVICE
    )

    critic = GraphCritic().to(
        DEVICE
    )

    optimizer_g = torch.optim.Adam(
        generator.parameters(),
        lr=LEARNING_RATE,
        betas=(0.0, 0.9)
    )

    optimizer_c = torch.optim.Adam(
        critic.parameters(),
        lr=LEARNING_RATE,
        betas=(0.0, 0.9)
    )

    dataset_size = real_atoms.shape[0]
    # Calculate the empirical atom-count distribution
    # using only the training graphs.
    real_counts = (
        real_atoms.sum(dim=-1) > 0.5
    ).sum(dim=1).long()

    real_count_histogram = torch.bincount(
        real_counts - 1,
        minlength=MAX_NODES
    ).float()

    real_count_distribution = (
        real_count_histogram
        / real_count_histogram.sum().clamp(min=1.0)
    ).detach()

    history = []

    print("\nStarting connected GAN training")
    print("--------------------------------")
    print("Device:", DEVICE)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Critic steps:", CRITIC_STEPS)

    for epoch in range(1, EPOCHS + 1):

        permutation = torch.randperm(
            dataset_size,
            device=DEVICE
        )

        epoch_c = []
        epoch_g = []
        epoch_gp = []
        epoch_atoms = []
        epoch_valence = []
        epoch_count_distribution = []

        for start in range(
            0,
            dataset_size,
            BATCH_SIZE
        ):

            indices = permutation[
                start:start + BATCH_SIZE
            ]

            real_a = real_atoms[indices]
            real_b = real_bonds[indices]

            batch_size = len(indices)

            # ----------------------------------------------
            # TRAIN CRITIC
            # ----------------------------------------------

            for _ in range(CRITIC_STEPS):

                optimizer_c.zero_grad(
                    set_to_none=True
                )

                noise = torch.randn(
                    batch_size,
                    LATENT_DIM,
                    device=DEVICE
                )

                with torch.no_grad():

                    fake_a, fake_b, _, _ = generator(
                        noise,
                        stochastic=True
                    )

                real_scores = critic(
                    real_a,
                    real_b
                )

                fake_scores = critic(
                    fake_a,
                    fake_b
                )

                gp = calculate_gradient_penalty(
                    critic,
                    real_a,
                    real_b,
                    fake_a,
                    fake_b
                )

                critic_loss = (
                    fake_scores.mean()
                    - real_scores.mean()
                    + GRADIENT_PENALTY_WEIGHT * gp
                )

                critic_loss.backward()
                optimizer_c.step()

            # ----------------------------------------------
            # TRAIN GENERATOR
            # ----------------------------------------------

            optimizer_g.zero_grad(
                set_to_none=True
            )

            noise = torch.randn(
                batch_size,
                LATENT_DIM,
                device=DEVICE
            )

            generated_a, generated_b, node_mask, extra_edges = (
                generator(
                    noise,
                    stochastic=True
                )
            )

            # Freeze critic parameters but preserve gradient
            # propagation from critic output to generator.
            for parameter in critic.parameters():
                parameter.requires_grad_(False)

            generated_scores = critic(
                generated_a,
                generated_b
            )

            adversarial_loss = (
                -generated_scores.mean()
            )

            # --------------------------------------------------
            # COUNT DISTRIBUTION REGULARIZATION
            # --------------------------------------------------

            # Use a larger latent batch for a more stable estimate
            # of the generated molecular-size distribution.
            count_noise = torch.randn(
                COUNT_REG_BATCH_SIZE,
                LATENT_DIM,
                device=DEVICE
            )

            count_hidden = generator.trunk(count_noise)

            count_logits = generator.count_head(count_hidden)

            generated_count_distribution = F.softmax(
                count_logits,
                dim=-1
            ).mean(dim=0)

            count_distribution_loss = F.kl_div(
                torch.log(
                    generated_count_distribution.clamp(min=1e-8)
                ),
                real_count_distribution,
                reduction="sum"
            )


            valence_penalty = calculate_valence_penalty(
                generated_a,
                generated_b
            )


            extra_edge_penalty = (
                extra_edges.sum(dim=(1, 2)).mean()
                / node_mask.sum(dim=1).mean().clamp(min=1.0)
            )

            generator_loss = (
                adversarial_loss
                + VALENCE_LOSS_WEIGHT * valence_penalty
                + EXTRA_EDGE_LOSS_WEIGHT * extra_edge_penalty
                + COUNT_DISTRIBUTION_LOSS_WEIGHT
                 * count_distribution_loss
            )

            generator_loss.backward()
            optimizer_g.step()

            for parameter in critic.parameters():
                parameter.requires_grad_(True)

            # ----------------------------------------------
            # RECORD METRICS
            # ----------------------------------------------

            epoch_c.append(
                float(critic_loss.item())
            )

            epoch_g.append(
                float(generator_loss.item())
            )

            epoch_gp.append(
                float(gp.item())
            )

            epoch_atoms.append(
                float(node_mask.sum(dim=1).mean().item())
            )

            epoch_valence.append(
                float(valence_penalty.item())
            )
  
            
            epoch_count_distribution.append(
                float(count_distribution_loss.item())
            )

        record = {
            "epoch": epoch,
            "critic_loss": float(np.mean(epoch_c)),
            "generator_loss": float(np.mean(epoch_g)),
            "gradient_penalty": float(np.mean(epoch_gp)),
            "generated_mean_atoms": float(np.mean(epoch_atoms)),
            "valence_penalty": float(np.mean(epoch_valence)),
            "count_distribution_loss": float(
                np.mean(epoch_count_distribution)
            )
        }

        history.append(record)

        if (
            epoch == 1
            or epoch % 5 == 0
            or epoch == EPOCHS
        ):

            print(
                f"Epoch {epoch:03d}/{EPOCHS} | "
                f"Critic: {record['critic_loss']:.4f} | "
                f"Generator: {record['generator_loss']:.4f} | "
                f"GP: {record['gradient_penalty']:.4f} | "
                f"Mean atoms: {record['generated_mean_atoms']:.2f} | "
                f"Valence: {record['valence_penalty']:.4f}"
                f"Count KL: {record['count_distribution_loss']:.4f} | "
            )

    # Save training history.
    history_df = pd.DataFrame(history)

    history_df.to_csv(
        RESULTS_DIR / "phase5_connected_gan_training_history.csv",
        index=False
    )

    # Save checkpoint.
    checkpoint = {
        "generator_state_dict": generator.state_dict(),
        "critic_state_dict": critic.state_dict(),
        "latent_dim": LATENT_DIM,
        "max_nodes": MAX_NODES,
        "atom_numbers": ATOM_NUMBERS,
        "epochs": EPOCHS,
        "seed": SEED
    }

    torch.save(
        checkpoint,
        MODELS_DIR / "phase5_connected_molecular_gan.pt"
    )

    print("\nGAN training completed.")
    print("Checkpoint saved.")

    return generator, history_df


# ============================================================
# 9. RDKit GRAPH DECODING
# ============================================================

def decode_generated_graph(
    atom_features,
    bond_features
):

    active_indices = np.where(
        atom_features.sum(axis=1) > 0.5
    )[0]

    if len(active_indices) == 0:
        raise ValueError("No atoms generated.")

    rw_mol = Chem.RWMol()

    old_to_new = {}

    # Add atoms.
    for old_index in active_indices:

        atom_category = int(
            np.argmax(atom_features[old_index])
        )

        if atom_category >= len(ATOM_NUMBERS):
            raise ValueError(
                "Unsupported atom category."
            )

        atomic_number = ATOM_NUMBERS[
            atom_category
        ]

        new_index = rw_mol.AddAtom(
            Chem.Atom(int(atomic_number))
        )

        old_to_new[old_index] = new_index

    # Add undirected bonds.
    for position, old_i in enumerate(active_indices):

        for old_j in active_indices[position + 1:]:

            bond_vector = bond_features[
                old_i,
                old_j,
                :NUM_VALID_BONDS
            ]

            if bond_vector.sum() < 0.5:
                continue

            bond_category = int(
                np.argmax(bond_vector)
            )

            bond_type = BOND_TYPES[
                bond_category
            ]

            new_i = old_to_new[old_i]
            new_j = old_to_new[old_j]

            rw_mol.AddBond(
                new_i,
                new_j,
                bond_type
            )

            if bond_type == Chem.rdchem.BondType.AROMATIC:

                rw_mol.GetAtomWithIdx(
                    new_i
                ).SetIsAromatic(True)

                rw_mol.GetAtomWithIdx(
                    new_j
                ).SetIsAromatic(True)

                bond = rw_mol.GetBondBetweenAtoms(
                    new_i,
                    new_j
                )

                bond.SetIsAromatic(True)

    mol = rw_mol.GetMol()

    Chem.SanitizeMol(mol)

    canonical_smiles = Chem.MolToSmiles(
        mol,
        canonical=True
    )

    return mol, canonical_smiles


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

def generate_molecules(
    generator,
    train_metadata,
    test_metadata
):

    generator.eval()

    generated_records = []

    print("\nGenerating molecules...")
    print("Requested samples:", NUM_GENERATED)

    with torch.no_grad():

        while len(generated_records) < NUM_GENERATED:

            current_batch_size = min(
                GENERATION_BATCH_SIZE,
                NUM_GENERATED - len(generated_records)
            )

            noise = torch.randn(
                current_batch_size,
                LATENT_DIM,
                device=DEVICE
            )

            atom_batch, bond_batch, _, _ = generator(
                noise,
                stochastic=False
            )

            atom_batch = atom_batch.cpu().numpy()
            bond_batch = bond_batch.cpu().numpy()

            for index in range(current_batch_size):

                record = {
                    "sample_id": len(generated_records) + 1,
                    "valid": False,
                    "connected": False,
                    "num_atoms": int(
                        (
                            atom_batch[index].sum(axis=1)
                            > 0.5
                        ).sum()
                    ),
                    "canonical_smiles": "",
                    "failure_reason": ""
                }

                try:

                    mol, smiles = decode_generated_graph(
                        atom_batch[index],
                        bond_batch[index]
                    )

                    record["valid"] = True

                    record["canonical_smiles"] = smiles

                    record["connected"] = (
                        len(Chem.GetMolFrags(mol)) == 1
                    )

                except Exception as error:

                    record["failure_reason"] = (
                        str(error).replace("\n", " ")[:300]
                    )

                generated_records.append(record)

            print(
                f"Generated: {len(generated_records)}/{NUM_GENERATED}",
                end="\r"
            )

    print("\nGeneration completed.")

    generated_df = pd.DataFrame(
        generated_records
    )

    train_smiles = canonical_smiles_set(
        train_metadata["smiles"]
    )

    test_smiles = canonical_smiles_set(
        test_metadata["smiles"]
    )

    generated_df["unique_generated"] = False
    generated_df["novel_vs_train"] = False
    generated_df["novel_vs_test"] = False

    seen = set()

    for index, row in generated_df[
        generated_df["valid"]
    ].iterrows():

        smiles = row["canonical_smiles"]

        unique = smiles not in seen

        generated_df.at[
            index, "unique_generated"
        ] = unique

        generated_df.at[
            index, "novel_vs_train"
        ] = smiles not in train_smiles

        generated_df.at[
            index, "novel_vs_test"
        ] = smiles not in test_smiles

        seen.add(smiles)

    # Save all attempts.
    generated_df.to_csv(
        RESULTS_DIR / "phase5_connected_generated_molecules.csv",
        index=False
    )

    # Save unique valid structures.
    unique_valid = generated_df[
        generated_df["valid"]
        & generated_df["unique_generated"]
    ].copy()

    unique_valid.to_csv(
        RESULTS_DIR / "phase5_connected_unique_valid_molecules.csv",
        index=False
    )

    valid_df = generated_df[
        generated_df["valid"]
    ]

    connected_df = valid_df[
        valid_df["connected"]
    ]

    unique_connected = connected_df[
        connected_df["unique_generated"]
    ]

    valid_count = len(valid_df)
    connected_count = len(connected_df)

    summary = {

        "requested_samples": int(NUM_GENERATED),

        "valid_samples": int(valid_count),

        "validity_rate": (
            float(valid_count / NUM_GENERATED)
        ),

        "connected_valid_samples": int(
            connected_count
        ),

        "connected_rate_among_valid": (
            float(connected_count / valid_count)
            if valid_count else 0.0
        ),

        "unique_valid_molecules": int(
            len(unique_valid)
        ),

        "uniqueness_rate_among_valid": (
            float(len(unique_valid) / valid_count)
            if valid_count else 0.0
        ),

        "unique_connected_molecules": int(
            len(unique_connected)
        ),

        "novel_unique_connected_vs_train": int(
            unique_connected["novel_vs_train"].sum()
        ),

        "novelty_rate_vs_train_among_unique_connected": (
            float(
                unique_connected["novel_vs_train"].mean()
            )
            if len(unique_connected) else 0.0
        ),

        "mean_atoms_valid": (
            float(valid_df["num_atoms"].mean())
            if valid_count else 0.0
        ),

        "median_atoms_valid": (
            float(valid_df["num_atoms"].median())
            if valid_count else 0.0
        )
    }

    with open(
        RESULTS_DIR / "phase5_connected_gan_generation_report.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nGeneration evaluation")
    print("---------------------")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print("\nSaved:")
    print("- phase5_connected_gan_training_history.csv")
    print("- phase5_connected_generated_molecules.csv")
    print("- phase5_connected_unique_valid_molecules.csv")
    print("- phase5_connected_gan_generation_report.json")

    return generated_df, summary


# ============================================================
# 12. MAIN
# ============================================================

def main():

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 68)
    print("PHASE 5 - CONNECTED MOLECULAR GRAPH GAN")
    print("=" * 68)

    print("\nDevice:", DEVICE)

    (
        real_atoms,
        real_bonds,
        train_metadata,
        test_metadata
    ) = load_training_graphs()

    generator, history = train_gan(
        real_atoms,
        real_bonds
    )

    generated_df, summary = generate_molecules(
        generator,
        train_metadata,
        test_metadata
    )

    print("\n" + "=" * 68)
    print("PHASE 5 EXPERIMENT FINISHED")
    print("=" * 68)

    print(
        "Training used only the Phase 3 training graphs."
    )

    print(
        "Generated graph topology uses a spanning tree."
    )

    print(
        "RDKit determines chemical validity."
    )


if __name__ == "__main__":
    main()
