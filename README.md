
# Molecular Solubility Prediction & Generation

An end-to-end machine learning and deep learning framework for predicting aqueous molecular solubility, classifying solubility levels, and generating novel molecular structures using graph-based generative models.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![RDKit](https://img.shields.io/badge/RDKit-Cheminformatics-008080?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Status-Deployed-success?style=flat-square)

[![Live Dashboard](https://img.shields.io/badge/Live_Dashboard-Launch_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://molecular-solubility-prediction.streamlit.app/)

---

## 1. Project Overview

Aqueous solubility is a fundamental molecular property influencing drug discovery, pharmaceutical development, and chemical formulation.

This project investigates the application of traditional machine learning, graph neural networks, and generative adversarial networks to molecular solubility prediction and molecular generation.

The framework integrates molecular data preprocessing, cheminformatics-based feature engineering, scaffold-aware model evaluation, molecular graph learning, and interactive visualization within a unified analytical pipeline.

### Key Objectives

- Predict aqueous molecular solubility (LogS).
- Classify molecules into four solubility categories.
- Compare traditional machine learning and graph-based deep learning architectures.
- Generate novel molecular structures using a molecular GAN.
- Evaluate generated molecules using physicochemical descriptors and predicted solubility.
- Deliver an interactive, publicly deployed Streamlit dashboard.

---

## 2. Project Highlights

| Metric | Result |
| :--- | ---: |
| Molecular structures analyzed | 1,128 |
| Molecular descriptors | 13 |
| Morgan fingerprint dimensions | 2,048 |
| Graph node features | 28 |
| Graph edge features | 7 |
| Best regression R² | 0.9199 |
| Best classification accuracy | 77.99% |
| Valid generated molecules | 500 |
| Unique valid generated molecules | 286 |
| Molecular uniqueness | 57.2% |

---

## 3. Technology Stack

| Category | Technologies |
| :--- | :--- |
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Cheminformatics | RDKit |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch, PyTorch Geometric |
| Generative Modeling | Generative Adversarial Networks |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Application Development | Streamlit |
| Deployment | Streamlit Community Cloud |
| Version Control | Git, GitHub |

---

## 4. Dataset

The project uses the **Delaney ESOL dataset**, a benchmark dataset containing experimentally measured aqueous solubility values for 1,128 molecular compounds.

| Attribute | Description |
| :--- | :--- |
| Dataset | Delaney ESOL |
| Molecular representation | SMILES |
| Target variable | Experimental aqueous solubility (LogS) |
| Regression task | Continuous LogS prediction |
| Classification task | Four solubility categories |
| Evaluation strategy | Scaffold-aware data splitting |

The dataset undergoes molecular validation, canonicalization, duplicate analysis, missing-value inspection, and exploratory statistical analysis.

---

## 5. End-to-End Architecture

```mermaid
flowchart TD
    A[Delaney ESOL Dataset] --> B[Data Auditing and Preprocessing]
    B --> C[Molecular Feature Engineering]
    C --> D[Molecular Descriptors and Fingerprints]
    C --> E[Molecular Graph Representation]
    D --> F[Random Forest and XGBoost]
    E --> G[Dual-Head Graph Neural Network]
    E --> H[Molecular GAN]
    F --> I[Model Performance Evaluation]
    G --> I
    H --> J[Generated Molecule Validation]
    J --> K[Solubility Prediction]
    G --> K
    I --> L[Streamlit Dashboard]
    K --> L
```

---

## 6. Project Methodology

### Phase 1 — Exploratory Data Analysis

- Molecular dataset auditing and validation.
- SMILES canonicalization and duplicate analysis.
- Solubility distribution analysis.
- Physicochemical property exploration.
- Statistical correlation analysis.

### Phase 2 — Molecular Feature Engineering

Three complementary molecular representations are constructed:

| Representation | Dimensions | Purpose |
| :--- | :--- | :--- |
| Molecular descriptors | 13 | Physicochemical properties |
| Morgan fingerprints | 2,048 | Structural information |
| Graph node features | 28 | Atom-level representation |
| Graph edge features | 7 | Bond-level representation |

### Phase 3 — Baseline Machine Learning

Random Forest and XGBoost models are developed for:

- Molecular solubility regression.
- Multiclass solubility classification.
- Scaffold-aware model evaluation.
- Comparative performance analysis.

### Phase 4 — Graph Neural Network

A dual-head graph neural network learns directly from molecular graph representations.

The architecture performs two prediction tasks:

- Continuous LogS regression.
- Multiclass solubility classification.

This approach enables shared molecular representation learning across both prediction objectives.

### Phase 5 — Molecular Generation

A graph-based generative adversarial network is developed to generate molecular structures.

Generated molecules are evaluated for:

- RDKit chemical validity.
- Molecular connectedness.
- Structural uniqueness.
- Novelty relative to the GAN training dataset.

### Phase 6 — Generated Molecule Evaluation

Unique valid generated molecules undergo physicochemical descriptor calculation and GNN-based solubility prediction.

The resulting molecular candidates are analyzed according to their predicted solubility categories and molecular properties.

---

## 7. Model Performance

### Regression Performance

| Model | R² | MAE | RMSE |
| :--- | ---: | ---: | ---: |
| Random Forest | 0.8972 | 0.4364 | 0.6295 |
| **XGBoost** | **0.9199** | **0.4180** | **0.5556** |
| Dual-Head GNN | 0.8443 | 0.5985 | 0.7744 |

### Classification Performance

| Model | Accuracy | Macro F1 |
| :--- | ---: | ---: |
| Random Forest | 77.36% | 0.7598 |
| **XGBoost** | **77.99%** | **0.7694** |
| Dual-Head GNN | 75.47% | 0.7351 |

XGBoost achieved the strongest predictive performance on the evaluated dataset. The dual-head GNN provides an alternative approach based on direct molecular graph representation learning.

---

## 8. Molecular Generation Results

| Evaluation Metric | Result |
| :--- | ---: |
| Valid generated molecules | 500 |
| Unique valid molecules | 286 |
| Uniqueness | 57.2% |
| Unique molecules evaluated | 286 |

### Predicted Solubility Distribution

| Solubility Category | Molecules | Percentage |
| :--- | ---: | ---: |
| Very Low | 28 | 9.79% |
| Low | 93 | 32.52% |
| Moderate | 147 | 51.40% |
| High | 18 | 6.29% |
| **Total** | **286** | **100%** |

The generated molecular candidates demonstrate a range of predicted solubility properties, with the largest proportion falling within the moderate solubility category.

---

## 9. Interactive Dashboard

The project includes a publicly deployed Streamlit application for exploring molecular properties, model performance, and generated molecular candidates.

### Dashboard Features

- Exploratory molecular data analysis.
- Interactive physicochemical property visualizations.
- Regression and classification model comparisons.
- Graph neural network performance analysis.
- Molecular generation analysis.
- Generated molecule evaluation.
- SMILES-based molecular solubility prediction.

**Live Application:** [Launch Streamlit Dashboard](https://molecular-solubility-prediction.streamlit.app/)

---

## 10. Repository Structure

```text
molecular-solubility-prediction/
│
├── data/
│   ├── raw/                    # Original molecular dataset
│   └── processed/              # Engineered molecular features
│
├── models/                     # Trained model checkpoints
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
├── results/
│   ├── figures/                # Exploratory visualizations
│   ├── phase1_*                # Dataset audit
│   ├── phase2_*                # Feature engineering
│   ├── phase3_*                # Baseline model evaluation
│   ├── phase4_*                # GNN evaluation
│   ├── phase5_v2_*             # Molecular generation
│   └── phase6_*                # Generated molecule evaluation
│
├── archive/
│   └── experiments/            # Previous GAN experiments
│
├── documentation/              # Technical documentation
├── app.py                      # Streamlit application
├── requirements.txt            # Project dependencies
├── .gitignore
└── README.md
```

---

## 11. Installation and Usage

### Clone the Repository

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/molecular-solubility-prediction.git
cd molecular-solubility-prediction
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Activate the environment on Linux or macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Launch the Dashboard

```bash
streamlit run app.py
```

The application will be available locally at:

http://localhost:8501

---

## 12. Key Findings

- XGBoost achieved the highest regression and classification performance among the evaluated models.
- Molecular descriptors and fingerprints provided effective representations for solubility prediction.
- The dual-head GNN enabled simultaneous regression and classification using molecular graphs.
- The molecular GAN produced 286 unique valid molecular structures.
- Approximately 51.4% of the evaluated generated molecules were predicted to exhibit moderate solubility.
- The deployed dashboard integrates predictive modeling, molecular generation results, and interactive analytics into a unified application.

---

## 13. Limitations

- The ESOL dataset has limited molecular size and chemical diversity.
- Generated molecule solubility values are model predictions rather than experimentally measured values.
- RDKit chemical validity does not establish practical synthesizability, stability, or biological activity.
- Molecular novelty is evaluated relative to the GAN training dataset.
- Predictive performance may vary for molecules outside the training chemical domain.

---

## 14. References

- Delaney, J. S. (2004). ESOL: Estimating Aqueous Solubility Directly from Molecular Structure. *Journal of Chemical Information and Computer Sciences*, 44(3), 1000–1005.
- [RDKit Documentation](https://www.rdkit.org/docs/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [PyTorch Geometric Documentation](https://pytorch-geometric.readthedocs.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

## Author

### Akshay Murali

**MSc Computer Science | Data Analytics & Engineering**

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/AkshayM2503)
[![Portfolio](https://img.shields.io/badge/Portfolio-142B4A?style=for-the-badge&logo=googlechrome&logoColor=white)](https://www.akshaymurali.tech/)
[![Live Dashboard](https://img.shields.io/badge/Live_Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://molecular-solubility-prediction.streamlit.app/)



---

*Developed as an end-to-end machine learning and computational chemistry portfolio project.*
