# Molecular Solubility Prediction & Generation

A machine learning project for predicting molecular solubility, classifying compounds into solubility categories, and exploring newly generated molecular structures using graph-based deep learning and generative modelling.

The project combines traditional machine learning, a dual-head Graph Neural Network (GNN), and a molecular Generative Adversarial Network (GAN). An interactive Streamlit application brings the dataset, model evaluation, generated molecules, and prediction workflow together.

## Project Overview

Molecular solubility is an important physicochemical property in drug discovery and chemical research. This project explores how molecular representations and machine learning models can be used to estimate aqueous solubility and investigate generated molecular structures.

The project uses the **Delaney ESOL dataset** and follows a six-phase workflow, progressing from dataset auditing and feature engineering to predictive modelling, molecular generation, and generated-molecule evaluation.

### Key Highlights

- 1,128 molecules from the Delaney ESOL dataset.
- Molecular descriptor and Morgan fingerprint feature engineering.
- Graph-based molecular representations.
- Random Forest and XGBoost baseline models.
- Dual-head GNN for LogS regression and solubility classification.
- Molecular graph GAN for generating candidate structures.
- Evaluation of generated molecules using structural checks and GNN predictions.
- Interactive Streamlit application for exploring results and predicting molecular properties.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn, XGBoost |
| Deep learning | PyTorch, PyTorch Geometric |
| Cheminformatics | RDKit |
| Visualisation | Plotly |
| Application | Streamlit |
| Molecular representations | Molecular descriptors, Morgan fingerprints, graph features |

## Project Workflow

The project is organised into six phases.

### Phase 1 — Dataset Audit

- Load and inspect the Delaney ESOL dataset.
- Examine missing values, duplicates, and molecular structures.
- Audit SMILES representations and canonical molecular structures.
- Prepare the audited dataset for subsequent modelling.

**Output:** Audited molecular dataset and dataset audit report.

### Phase 2 — Molecular Feature Engineering

Three types of molecular representations are prepared:

- **Molecular descriptors:** 13 physicochemical descriptors.
- **Morgan fingerprints:** 2,048-bit molecular fingerprints.
- **Molecular graph features:** 28 node features and 7 edge features.

These representations support both conventional machine learning and graph-based deep learning.

**Output:** Processed molecular features and graph representations.

### Phase 3 — Baseline Machine Learning Models

Random Forest and XGBoost models are trained for two tasks:

1. **Regression:** Predict continuous LogS values.
2. **Classification:** Assign molecules to project-defined solubility categories.

The baseline models provide a benchmark for evaluating the graph neural network.

### Phase 4 — Dual-Head Graph Neural Network

A dual-head GNN is developed using molecular graph representations.

The architecture contains two prediction heads:

- **Regression head:** Estimates molecular LogS.
- **Classification head:** Predicts the solubility category.

Both tasks are learned through a shared graph-based representation.

### Phase 5 — Molecular GAN

A molecular graph generative model is developed using a generator and a WGAN-GP critic.

The model generates candidate molecular structures represented through atom and bond features.

Generated structures are processed using RDKit for molecular validity checks, connectedness checks, and uniqueness analysis.

### Phase 6 — Generated Molecule Evaluation

The generated molecules are evaluated using:

- Structural validity.
- Molecular connectedness.
- Uniqueness.
- Novelty relative to the GAN training split.
- Molecular descriptor analysis.
- GNN-predicted LogS values and solubility categories.

The trained GNN is used to estimate properties of the generated candidates.

## Model Performance

### Regression Results

| Model | R² | MAE | RMSE |
|---|---:|---:|---:|
| Random Forest | 0.897 | 0.436 | 0.629 |
| XGBoost | **0.920** | **0.418** | **0.556** |
| Dual-Head GNN | 0.844 | 0.599 | 0.774 |

### Classification Results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Random Forest | 0.774 | 0.760 |
| XGBoost | **0.780** | **0.769** |
| Dual-Head GNN | 0.755 | 0.735 |

The baseline XGBoost model achieved the strongest results among the evaluated models on both regression and classification tasks.

The GNN provides an alternative graph-based modelling approach and is also used to evaluate generated molecular structures.

*Metrics are reported from the project's saved test evaluations.*

## Molecular Generation Results

The molecular GAN generated candidate structures that were subsequently filtered and evaluated.

| Metric | Result |
|---|---:|
| Valid generated molecules | 500 |
| Unique valid molecules | 286 |
| Uniqueness rate | 57.2% |

The unique valid molecules were further evaluated using the trained GNN.

### Generated Molecule Solubility Categories

| Predicted category | Molecules |
|---|---:|
| Very low | 28 |
| Low | 93 |
| Moderate | 147 |
| High | 18 |
| **Total evaluated** | **286** |

These categories are based on GNN predictions, not experimental measurements.

## Interactive Streamlit Application

The project includes an interactive application designed to explore the dataset, model performance, generated structures, and molecular predictions.

The application provides the following functionality:

### Project Overview
- Project summary and workflow.
- Dataset and modelling highlights.
- Key project results.

### Model Evaluation
- Regression and classification performance.
- Comparison of baseline models and GNN.
- Model evaluation metrics and visualisations.

### Dataset Explorer
- Explore molecular records.
- Inspect molecular properties and solubility categories.
- Examine dataset distributions.

### GAN Molecule Explorer
- Explore generated molecular structures.
- Inspect molecular validity and generation statistics.
- Review predicted LogS values and solubility categories.

### Live Prediction
- Enter one or more molecular SMILES strings.
- Validate molecular inputs.
- Generate LogS regression predictions.
- Predict solubility categories.
- Inspect molecular descriptors and prediction outputs.

### Methodology & Report
- Review the six-phase project methodology.
- Explore the model architecture and evaluation approach.
- Download the project report.

## Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

Replace the repository URL with the actual GitHub repository URL.

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows**

```bash
.venv\Scripts\activate
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

Install the core project dependencies:

```bash
pip install numpy pandas scikit-learn xgboost
pip install streamlit plotly rdkit
```

Install PyTorch and PyTorch Geometric using the installation instructions appropriate for your Python and PyTorch environment.

```bash
pip install torch
pip install torch-geometric
```

### 4. Prepare project files

Ensure the required dataset, trained model checkpoint, processed data, and result files are available in their expected directories.

The Streamlit application expects files such as:

- `data/raw/delaney-processed.csv`
- `data/processed/phase1_audited_dataset.csv`
- `results/phase3_model_metrics.csv`
- `results/phase4_gnn_metrics.json`
- `results/phase5_v2_generation_report.json`
- `models/phase4_dual_head_gnn.pt`

Additional result files are used by the dataset explorer, model evaluation, GAN explorer, and prediction pages.

### 5. Run the application

```bash
streamlit run app.py
```

The application will be available at the local address displayed in the terminal, typically:

```text
http://localhost:8501
```

## Repository Structure

The following is a logical overview of the project's main components. Actual filenames and folders may vary depending on the final repository organisation.

molecular-solubility-ml/
│
├── app.py
│
├── data/
│   ├── raw/
│   │   └── delaney-processed.csv
│   │
│   └── processed/
│       ├── phase1_audited_dataset.csv
│       ├── molecular_descriptors.csv
│       ├── morgan_fingerprints.csv
│       ├── graph_data.npz
│       └── graph_metadata.csv
│
├── models/
│   ├── dual_head_gnn.pt
│   ├── random_forest_classifier.pkl
│   ├── random_forest_regressor.pkl
│   ├── xgboost_classifier.pkl
│   └── xgboost_regressor.pkl
│
├── results/
│   ├── figures/
│   │   ├── molecular_weight_vs_logS.png
│   │   ├── numeric_correlation_heatmap.png
│   │   └── target_distribution.png
│   │
│   ├── phase1_audit_report.json
│   ├── phase2_feature_report.txt
│   │
│   ├── phase3_model_metrics.csv
│   ├── phase3_scaffold_split.csv
│   ├── phase3_test_predictions.csv
│   ├── phase3_training_report.json
│   │
│   ├── phase4_gnn_classification_report.txt
│   ├── phase4_gnn_confusion_matrix.csv
│   ├── phase4_gnn_metrics.csv
│   ├── phase4_gnn_metrics.json
│   ├── phase4_gnn_test_predictions.csv
│   ├── phase4_training_history.csv
│   │
│   ├── phase5_v2_best_checkpoint_report.json
│   ├── phase5_v2_generation_report.json
│   ├── phase5_v2_generated_molecules.csv
│   ├── phase5_v2_training_history.csv
│   ├── phase5_v2_unique_valid_molecules.csv
│   │
│   ├── phase6_evaluation_report.json
│   ├── phase6_generated_molecule_descriptors.csv
│   └── phase6_generated_molecule_predictions.csv
│
├── src/
│   ├── __init__.py
│   ├── exploratory_data_analysis.py
│   ├── molecular_feature_engineering.py
│   ├── baseline_model_training.py
│   ├── dual_head_gnn_training.py
│   ├── molecular_gan_training.py
│   ├── molecular_graph_validation.py
│   ├── gan_data_split_validation.py
│   └── generated_molecule_evaluation.py
│
├── archive/
│   └── experiments/
│       ├── molecular_gan_initial_experiment.py
│       └── molecular_gan_experiment.py
│
├── documentation/
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Important Limitations

- **Dataset size:** The ESOL dataset contains 1,128 molecules and has limited chemical diversity. Generalisation to substantially different chemical spaces is uncertain.
- **Model predictions:** Predicted LogS values are estimates and should not be treated as experimentally measured values.
- **Generated molecules:** GAN-generated structures do not have experimental solubility labels. Their LogS values and categories are inferred using the trained GNN.
- **Molecular validity:** RDKit sanitisation and graph connectedness checks do not establish whether a molecule can be synthesised in a laboratory.
- **Novelty:** Novelty is measured relative to the GAN training split used in this project.
- **Experimental validation:** Predictions do not establish actual solubility, safety, biological activity, or experimental feasibility.

## Future Improvements

Potential extensions include:

- Evaluating additional molecular graph architectures.
- Improving molecular generation validity and diversity.
- Exploring larger and more chemically diverse datasets.
- Comparing generated structures with experimentally measured properties.
- Adding external validation datasets.
- Investigating uncertainty estimation for molecular predictions.

## Project Objective

This project demonstrates an end-to-end machine learning workflow for molecular property prediction and molecular generation, combining conventional machine learning, graph neural networks, generative modelling, cheminformatics, and interactive data exploration.

It aims to connect predictive modelling with molecular representation and generation while making the complete workflow accessible through an interactive application.