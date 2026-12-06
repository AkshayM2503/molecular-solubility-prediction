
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
# CONFIGURATION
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
LATENT_DIM = 128
HIDDEN_DIM = 64

BATCH_SIZE = 32
EPOCHS = 150

LEARNING_RATE = 0.0001
GRADIENT_PENALTY_WEIGHT = 10.0

NUM_GENERATED = 500
GENERATION_BATCH_SIZE = 32

# Atom categories in the exact order used in Phase 2.
ATOM_NUMBERS = [1, 6, 7, 8, 9, 15, 16, 17, 35, 53]

# Bond categories in the exact order used in Phase 2.
# The fifth category is the unknown bond category.
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

NUM_ATOM_CLASSES = 11
NUM_BOND_CLASSES = 5

# Generator categories:
# Atom: 11 real atom categories + 1 padding category.
# Bond: 1 no-bond category + 5 bond categories.
NUM_GENERATOR_ATOM_CLASSES = NUM_ATOM_CLASSES + 1
NUM_GENERATOR_BOND_CLASSES = NUM_BOND_CLASSES + 1


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(4)


# ============================================================
# GENERATOR
# ============================================================

class MolecularGraphGenerator(nn.Module):

    def __init__(
        self,
        latent_dim=LATENT_DIM,
        max_nodes=MAX_NODES
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.max_nodes = max_nodes

        node_output_size = (
            max_nodes * NUM_GENERATOR_ATOM_CLASSES
        )

        edge_output_size = (
            max_nodes
            * max_nodes
            * NUM_GENERATOR_BOND_CLASSES
        )

        self.network = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LeakyReLU(0.2),

            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),

            nn.Linear(
                512,
                node_output_size + edge_output_size
            )
        )

    def forward(self, z, stochastic=True):

        batch_size = z.shape[0]

        output = self.network(z)

        node_size = (
            self.max_nodes
            * NUM_GENERATOR_ATOM_CLASSES
        )

        node_logits = output[:, :node_size]

        edge_logits = output[:, node_size:]

        node_logits = node_logits.reshape(
            batch_size,
            self.max_nodes,
            NUM_GENERATOR_ATOM_CLASSES
        )

        edge_logits = edge_logits.reshape(
            batch_size,
            self.max_nodes,
            self.max_nodes,
            NUM_GENERATOR_BOND_CLASSES
        )

        # Enforce symmetric bond predictions.
        edge_logits = (
            edge_logits
            + edge_logits.transpose(1, 2)
        ) / 2.0

        # Disallow self-bonds.
        diagonal_mask = torch.eye(
            self.max_nodes,
            device=z.device,
            dtype=torch.bool
        ).unsqueeze(0).unsqueeze(-1)

        edge_logits = edge_logits.masked_fill(
            diagonal_mask,
            -10.0
        )

        # Force the no-bond category on the diagonal.
        no_bond_diagonal = (
            torch.zeros_like(edge_logits)
        )

        no_bond_diagonal[..., 0] = 10.0

        edge_logits = torch.where(
            diagonal_mask,
            no_bond_diagonal,
            edge_logits
        )

        if stochastic:

            node_categories = F.gumbel_softmax(
                node_logits,
                tau=1.0,
                hard=True,
                dim=-1
            )

            edge_categories = F.gumbel_softmax(
                edge_logits,
                tau=1.0,
                hard=True,
                dim=-1
            )

        else:

            node_indices = node_logits.argmax(dim=-1)

            node_categories = F.one_hot(
                node_indices,
                num_classes=NUM_GENERATOR_ATOM_CLASSES
            ).float()

            edge_indices = edge_logits.argmax(dim=-1)

            edge_categories = F.one_hot(
                edge_indices,
                num_classes=NUM_GENERATOR_BOND_CLASSES
            ).float()

        # The final atom category is the padding category.
        atom_features = node_categories[..., :NUM_ATOM_CLASSES]

        # A node is present if it is not padding.
        node_mask = atom_features.sum(dim=-1, keepdim=True)

        # Remove bonds connected to padded nodes.
        pair_mask = (
            node_mask
            * node_mask.transpose(1, 2)
        )

        # Ignore the no-bond category.
        bond_features = edge_categories[..., 1:]

        bond_features = bond_features * pair_mask.unsqueeze(-1)

        return atom_features, bond_features


# ============================================================
# GRAPH DISCRIMINATOR / CRITIC
# ============================================================

class MolecularGraphCritic(nn.Module):

    def __init__(
        self,
        hidden_dim=HIDDEN_DIM
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        self.input_layer = nn.Linear(
            NUM_ATOM_CLASSES + 1,
            hidden_dim
        )

        self.message_layers = nn.ModuleList([
            nn.Linear(
                hidden_dim + NUM_BOND_CLASSES * hidden_dim,
                hidden_dim
            ),
            nn.Linear(
                hidden_dim + NUM_BOND_CLASSES * hidden_dim,
                hidden_dim
            )
        ])

        self.output_network = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.LeakyReLU(0.2),

            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),

            nn.Linear(64, 1)
        )

    def forward(self, atom_features, bond_features):

        # Derive node presence from atom feature mass.
        node_mask = atom_features.sum(
            dim=-1,
            keepdim=True
        ).clamp(0.0, 1.0)

        node_input = torch.cat(
            [atom_features, node_mask],
            dim=-1
        )

        h = F.leaky_relu(
            self.input_layer(node_input),
            negative_slope=0.2
        )

        # Message passing using each bond category.
        for layer in self.message_layers:

            messages = []

            for bond_type in range(NUM_BOND_CLASSES):

                adjacency = bond_features[..., bond_type]

                message = torch.bmm(
                    adjacency,
                    h
                )

                messages.append(message)

            combined_messages = torch.cat(
                messages,
                dim=-1
            )

            h = torch.cat(
                [h, combined_messages],
                dim=-1
            )

            h = F.leaky_relu(
                layer(h),
                negative_slope=0.2
            )

            h = h * node_mask

        # Masked mean pooling.
        node_count = node_mask.sum(
            dim=1
        ).clamp(min=1.0)

        mean_pool = (
            h * node_mask
        ).sum(dim=1) / node_count

        # Masked max pooling.
        masked_h = h.masked_fill(
            node_mask == 0,
            -1e6
        )

        max_pool = masked_h.max(dim=1).values

        # Handle a graph with no active atoms.
        max_pool = torch.where(
            node_count > 0,
            max_pool,
            torch.zeros_like(max_pool)
        )

        graph_embedding = torch.cat(
            [mean_pool, max_pool],
            dim=-1
        )

        return self.output_network(
            graph_embedding
        ).squeeze(-1)


# ============================================================
# DATASET PREPARATION
# ============================================================

def load_training_graphs():

    for file_path in [
        GRAPH_FILE,
        METADATA_FILE,
        SPLIT_FILE
    ]:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    graph_data = np.load(GRAPH_FILE)

    metadata = pd.read_csv(METADATA_FILE)

    split_df = pd.read_csv(SPLIT_FILE)

    required_split_columns = {
        "row_index",
        "split"
    }

    if not required_split_columns.issubset(
        split_df.columns
    ):
        raise ValueError(
            "Split file must contain row_index and split."
        )

    train_rows = set(
        split_df.loc[
            split_df["split"].astype(str).str.strip() == "train",
            "row_index"
        ].astype(int)
    )

    test_rows = set(
        split_df.loc[
            split_df["split"].astype(str).str.strip() == "test",
            "row_index"
        ].astype(int)
    )

    if train_rows.intersection(test_rows):
        raise ValueError(
            "Train and test row indices overlap."
        )

    node_features = graph_data["node_features"]
    edge_index = graph_data["edge_index"]
    edge_features = graph_data["edge_features"]

    graph_ptr = graph_data["graph_ptr"]
    edge_ptr = graph_data["edge_ptr"]

    if node_features.shape[1] != 28:
        raise ValueError(
            f"Expected 28 node features, got {node_features.shape[1]}."
        )

    if edge_features.shape[1] != 7:
        raise ValueError(
            f"Expected 7 edge features, got {edge_features.shape[1]}."
        )

    if len(metadata) != len(graph_ptr) - 1:
        raise ValueError(
            "Graph metadata and graph arrays do not align."
        )

    train_metadata = metadata[
        metadata["row_index"].astype(int).isin(train_rows)
    ].copy()

    test_metadata = metadata[
        metadata["row_index"].astype(int).isin(test_rows)
    ].copy()

    if len(train_metadata) != len(train_rows):
        raise ValueError(
            "Some training rows could not be matched to graph metadata."
        )

    if len(test_metadata) != len(test_rows):
        raise ValueError(
            "Some test rows could not be matched to graph metadata."
        )

    if len(train_metadata) != 969:
        raise ValueError(
            f"Expected 969 training graphs, found {len(train_metadata)}."
        )

    # Dense representations:
    # atoms: [number_of_graphs, 55, 11]
    # bonds: [number_of_graphs, 55, 55, 5]

    all_atoms = []
    all_bonds = []

    for _, row in train_metadata.iterrows():

        graph_index = int(row["graph_index"])

        node_start = int(graph_ptr[graph_index])
        node_end = int(graph_ptr[graph_index + 1])

        edge_start = int(edge_ptr[graph_index])
        edge_end = int(edge_ptr[graph_index + 1])

        number_of_nodes = node_end - node_start

        if number_of_nodes > MAX_NODES:
            raise ValueError(
                f"Graph {graph_index} has {number_of_nodes} atoms. "
                f"Maximum supported is {MAX_NODES}."
            )

        atoms = np.zeros(
            (MAX_NODES, NUM_ATOM_CLASSES),
            dtype=np.float32
        )

        bonds = np.zeros(
            (MAX_NODES, MAX_NODES, NUM_BOND_CLASSES),
            dtype=np.float32
        )

        local_nodes = node_features[
            node_start:node_end
        ]

        # Phase 2 atomic number one-hot columns are 0:11.
        atom_categories = local_nodes[:, :11]

        if not np.allclose(
            atom_categories.sum(axis=1),
            1.0
        ):
            raise ValueError(
                f"Invalid atom one-hot encoding in graph {graph_index}."
            )

        atoms[:number_of_nodes] = atom_categories

        # Convert global edge indices into local graph indices.
        local_edges = edge_index[:, edge_start:edge_end].copy()

        local_edges -= node_start

        local_edge_features = edge_features[
            edge_start:edge_end
        ]

        for edge_position in range(local_edges.shape[1]):

            source = int(local_edges[0, edge_position])
            destination = int(local_edges[1, edge_position])

            if not (
                0 <= source < number_of_nodes
                and 0 <= destination < number_of_nodes
            ):
                raise ValueError(
                    f"Invalid edge index in graph {graph_index}."
                )

            bond_category = int(
                np.argmax(
                    local_edge_features[edge_position, :5]
                )
            )

            bonds[
                source,
                destination,
                bond_category
            ] = 1.0

        all_atoms.append(atoms)
        all_bonds.append(bonds)

    atoms_array = np.stack(all_atoms)
    bonds_array = np.stack(all_bonds)

    print("\nTraining data loaded")
    print("--------------------")
    print("Training graphs:", len(atoms_array))
    print("Test graphs excluded:", len(test_metadata))
    print("Atom tensor:", atoms_array.shape)
    print("Bond tensor:", bonds_array.shape)
    print("Maximum atoms:", MAX_NODES)

    return (
        torch.tensor(
            atoms_array,
            dtype=torch.float32,
            device=DEVICE
        ),
        torch.tensor(
            bonds_array,
            dtype=torch.float32,
            device=DEVICE
        ),
        train_metadata,
        test_metadata
    )


# ============================================================
# WGAN-GP GRADIENT PENALTY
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
        retain_graph=True,
        only_inputs=True
    )

    atom_gradients = gradients[0].reshape(
        batch_size,
        -1
    )

    bond_gradients = gradients[1].reshape(
        batch_size,
        -1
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

    penalty = (
        (gradient_norm - 1.0) ** 2
    ).mean()

    return penalty


# ============================================================
# TRAINING
# ============================================================

def train_gan(real_atoms, real_bonds):

    generator = MolecularGraphGenerator().to(DEVICE)

    critic = MolecularGraphCritic().to(DEVICE)

    optimizer_g = torch.optim.Adam(
        generator.parameters(),
        lr=LEARNING_RATE,
        betas=(0.0, 0.9)
    )

    optimizer_d = torch.optim.Adam(
        critic.parameters(),
        lr=LEARNING_RATE,
        betas=(0.0, 0.9)
    )

    dataset_size = real_atoms.shape[0]

    history = []

    print("\nStarting GAN training")
    print("----------------------")
    print("Device:", DEVICE)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Training graphs:", dataset_size)

    for epoch in range(1, EPOCHS + 1):

        permutation = torch.randperm(
            dataset_size,
            device=DEVICE
        )

        epoch_critic_loss = []
        epoch_generator_loss = []
        epoch_gp = []
        epoch_generated_atoms = []

        for start in range(
            0,
            dataset_size,
            BATCH_SIZE
        ):

            indices = permutation[
                start:start + BATCH_SIZE
            ]

            real_atom_batch = real_atoms[indices]
            real_bond_batch = real_bonds[indices]

            current_batch_size = len(indices)

            # -----------------------------
            # Train critic
            # -----------------------------

            optimizer_d.zero_grad()

            noise = torch.randn(
                current_batch_size,
                LATENT_DIM,
                device=DEVICE
            )

            with torch.no_grad():

                fake_atoms, fake_bonds = generator(
                    noise,
                    stochastic=True
                )

            real_scores = critic(
                real_atom_batch,
                real_bond_batch
            )

            fake_scores = critic(
                fake_atoms,
                fake_bonds
            )

            gradient_penalty = calculate_gradient_penalty(
                critic,
                real_atom_batch,
                real_bond_batch,
                fake_atoms,
                fake_bonds
            )

            critic_loss = (
                fake_scores.mean()
                - real_scores.mean()
                + GRADIENT_PENALTY_WEIGHT
                * gradient_penalty
            )

            critic_loss.backward()

            optimizer_d.step()

            # -----------------------------
            # Train generator
            # -----------------------------

            optimizer_g.zero_grad()

            noise = torch.randn(
                current_batch_size,
                LATENT_DIM,
                device=DEVICE
            )

            generated_atoms, generated_bonds = generator(
                noise,
                stochastic=True
            )

            generated_scores = critic(
                generated_atoms,
                generated_bonds
            )

            generator_loss = -generated_scores.mean()

            generator_loss.backward()

            optimizer_g.step()

            # -----------------------------
            # Record metrics
            # -----------------------------

            epoch_critic_loss.append(
                float(critic_loss.item())
            )

            epoch_generator_loss.append(
                float(generator_loss.item())
            )

            epoch_gp.append(
                float(gradient_penalty.item())
            )

            epoch_generated_atoms.append(
                float(
                    generated_atoms.sum(dim=(1, 2)).mean().item()
                )
            )

        epoch_record = {
            "epoch": epoch,
            "critic_loss": float(np.mean(epoch_critic_loss)),
            "generator_loss": float(np.mean(epoch_generator_loss)),
            "gradient_penalty": float(np.mean(epoch_gp)),
            "generated_mean_atoms": float(
                np.mean(epoch_generated_atoms)
            )
        }

        history.append(epoch_record)

        if (
            epoch == 1
            or epoch % 10 == 0
            or epoch == EPOCHS
        ):

            print(
                f"Epoch {epoch:03d}/{EPOCHS} | "
                f"Critic: {epoch_record['critic_loss']:.4f} | "
                f"Generator: {epoch_record['generator_loss']:.4f} | "
                f"GP: {epoch_record['gradient_penalty']:.4f} | "
                f"Generated atoms: "
                f"{epoch_record['generated_mean_atoms']:.2f}"
            )

    # Save training history.
    history_df = pd.DataFrame(history)

    history_df.to_csv(
        RESULTS_DIR / "phase5_gan_training_history.csv",
        index=False
    )

    # Save model checkpoint.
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
        MODELS_DIR / "phase5_molecular_gan.pt"
    )

    print("\nGAN training completed.")
    print("Saved training history.")
    print("Saved model checkpoint.")

    return generator, critic, history_df


# ============================================================
# RDKit GRAPH DECODING
# ============================================================

def decode_generated_graph(
    atom_features,
    bond_features
):

    atom_categories = atom_features.argmax(axis=1)

    active_indices = [
        index
        for index, category in enumerate(atom_categories)
        if atom_features[index].sum() > 0.5
    ]

    if len(active_indices) == 0:
        raise ValueError("No atoms generated.")

    if len(active_indices) > MAX_NODES:
        raise ValueError("Generated graph exceeds maximum atom count.")

    rw_mol = Chem.RWMol()

    old_to_new = {}

    # Add atoms.
    for old_index in active_indices:

        atom_category = int(
            atom_categories[old_index]
        )

        if not 0 <= atom_category < len(ATOM_NUMBERS):
            raise ValueError(
                "Generated unknown atom category."
            )

        atomic_number = ATOM_NUMBERS[atom_category]

        atom = Chem.Atom(int(atomic_number))

        new_index = rw_mol.AddAtom(atom)

        old_to_new[old_index] = new_index

    # Add undirected bonds.
    for position, old_i in enumerate(active_indices):

        for old_j in active_indices[position + 1:]:

            bond_vector = bond_features[old_i, old_j]

            # All-zero vector means no bond.
            if bond_vector.sum() < 0.5:
                continue
            
            # Convert channel index 0-4 into category 1-5.
            bond_category = int(np.argmax(bond_vector)) + 1

            # Category 5 is the unknown bond category.
            if bond_category == 5:
                raise ValueError(
                    "Generated unknown bond category."
                )

            bond_type = BOND_TYPES[bond_category - 1]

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

    # RDKit sanitization checks valence and chemical consistency.
    Chem.SanitizeMol(mol)

    canonical_smiles = Chem.MolToSmiles(
        mol,
        canonical=True
    )

    return mol, canonical_smiles


# ============================================================
# GENERATE MOLECULES
# ============================================================

def generate_molecules(
    generator,
    train_metadata,
    test_metadata
):

    generator.eval()

    generated_records = []

    remaining = NUM_GENERATED

    print("\nGenerating molecular graphs...")
    print("Requested samples:", NUM_GENERATED)

    with torch.no_grad():

        while remaining > 0:

            current_batch_size = min(
                GENERATION_BATCH_SIZE,
                remaining
            )

            noise = torch.randn(
                current_batch_size,
                LATENT_DIM,
                device=DEVICE
            )

            atom_batch, bond_batch = generator(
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
                    "num_atoms": 0,
                    "canonical_smiles": "",
                    "failure_reason": ""
                }

                try:

                    atom_features = atom_batch[index]
                    bond_features = bond_batch[index]

                    record["num_atoms"] = int(
                        (atom_features.sum(axis=1) > 0.5).sum()
                    )

                    mol, smiles = decode_generated_graph(
                        atom_features,
                        bond_features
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

            remaining -= current_batch_size

            print(
                f"Generated attempts: "
                f"{len(generated_records)}/{NUM_GENERATED}",
                end="\r"
            )

    print("\nGeneration completed.")

    generated_df = pd.DataFrame(
        generated_records
    )

    # Structure sets for novelty analysis.
    train_smiles = set(
        train_metadata["smiles"].astype(str)
    )

    test_smiles = set(
        test_metadata["smiles"].astype(str)
    )

    valid_mask = generated_df["valid"]

    generated_df["unique_generated"] = False
    generated_df["novel_vs_train"] = False
    generated_df["novel_vs_test"] = False

    valid_indices = generated_df.index[
        valid_mask
    ].tolist()

    seen = set()

    for index in valid_indices:

        smiles = generated_df.at[
            index,
            "canonical_smiles"
        ]

        is_unique = smiles not in seen

        generated_df.at[
            index,
            "unique_generated"
        ] = is_unique

        generated_df.at[
            index,
            "novel_vs_train"
        ] = smiles not in train_smiles

        generated_df.at[
            index,
            "novel_vs_test"
        ] = smiles not in test_smiles

        seen.add(smiles)

    generated_df.to_csv(
        RESULTS_DIR / "phase5_generated_molecules.csv",
        index=False
    )

    # Unique valid molecules.
    unique_valid = generated_df[
        generated_df["valid"]
        & generated_df["unique_generated"]
    ].copy()

    unique_valid.to_csv(
        RESULTS_DIR / "phase5_unique_valid_molecules.csv",
        index=False
    )

    # Summary statistics.
    valid_count = int(
        generated_df["valid"].sum()
    )

    connected_count = int(
        generated_df.loc[
            generated_df["valid"],
            "connected"
        ].sum()
    )

    unique_count = len(unique_valid)

    novel_train_count = int(
        unique_valid["novel_vs_train"].sum()
    )

    novel_test_count = int(
        unique_valid["novel_vs_test"].sum()
    )

    summary = {
        "requested_samples": NUM_GENERATED,
        "valid_samples": valid_count,
        "validity_rate": valid_count / NUM_GENERATED,
        "connected_valid_samples": connected_count,
        "connected_rate_among_valid": (
            connected_count / valid_count
            if valid_count else 0.0
        ),
        "unique_valid_molecules": unique_count,
        "uniqueness_rate_among_valid": (
            unique_count / valid_count
            if valid_count else 0.0
        ),
        "unique_molecules_novel_vs_train": novel_train_count,
        "novelty_rate_vs_train": (
            novel_train_count / unique_count
            if unique_count else 0.0
        ),
        "unique_molecules_novel_vs_test": novel_test_count,
        "novelty_rate_vs_test": (
            novel_test_count / unique_count
            if unique_count else 0.0
        )
    }

    with open(
        RESULTS_DIR / "phase5_gan_generation_report.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nGeneration evaluation")
    print("---------------------")

    for key, value in summary.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nSaved:")
    print("phase5_generated_molecules.csv")
    print("phase5_unique_valid_molecules.csv")
    print("phase5_gan_generation_report.json")

    return generated_df, summary


# ============================================================
# MAIN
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

    print("=" * 65)
    print("PHASE 5 - MOLECULAR GRAPH GAN")
    print("=" * 65)

    print("\nDevice:", DEVICE)

    (
        real_atoms,
        real_bonds,
        train_metadata,
        test_metadata
    ) = load_training_graphs()

    generator, critic, history = train_gan(
        real_atoms,
        real_bonds
    )

    generated_df, summary = generate_molecules(
        generator,
        train_metadata,
        test_metadata
    )

    print("\n" + "=" * 65)
    print("PHASE 5 COMPLETED")
    print("=" * 65)

    print("\nImportant:")
    print(
        "Only RDKit-sanitized molecules are counted as valid."
    )
    print(
        "Novelty is measured using canonical SMILES."
    )
    print(
        "The GAN was trained only on the 969 training graphs."
    )


if __name__ == "__main__":
    main()
