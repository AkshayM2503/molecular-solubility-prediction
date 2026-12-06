from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Draw, Descriptors, Lipinski, rdMolDescriptors

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw" / "delaney-processed.csv"
DATA_AUDITED = ROOT / "data" / "processed" / "phase1_audited_dataset.csv"
DESCRIPTORS_FILE = ROOT / "data" / "processed" / "molecular_descriptors.csv"
METRICS_FILE = ROOT / "results" / "phase3_model_metrics.csv"
PHASE3_PREDICTIONS = ROOT / "results" / "phase3_test_predictions.csv"
PHASE4_METRICS = ROOT / "results" / "phase4_gnn_metrics.json"
PHASE4_PREDICTIONS = ROOT / "results" / "phase4_gnn_test_predictions.csv"
PHASE4_CM = ROOT / "results" / "phase4_gnn_confusion_matrix.csv"
PHASE4_HISTORY = ROOT / "results" / "phase4_training_history.csv"
PHASE1_REPORT = ROOT / "results" / "phase1_audit_report.json"
PHASE5_REPORT = ROOT / "results" / "phase5_v2_generation_report.json"
PHASE5_MOLECULES = ROOT / "results" / "phase5_v2_unique_valid_molecules.csv"
PHASE5_HISTORY = ROOT / "results" / "phase5_v2_training_history.csv"
PHASE6_PREDICTIONS = ROOT / "results" / "phase6_generated_molecule_predictions.csv"
PHASE6_DESCRIPTORS = ROOT / "results" / "phase6_generated_molecule_descriptors.csv"
GNN_CHECKPOINT = ROOT / "models" / "phase4_dual_head_gnn.pt"

CLASS_NAMES = ["Very low", "Low", "Moderate", "High"]
CLASS_COLORS = {
    "Very low": "#d95f59",
    "Low": "#e6a23c",
    "Moderate": "#2a9d8f",
    "High": "#4c78a8",
}
TARGET = "measured log solubility in mols per litre"


st.set_page_config(
    page_title="Molecular Solubility Intelligence",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.7rem; padding-bottom: 2.5rem;}
    [data-testid="stMetric"] {
        background: rgba(128,128,128,0.07);
        border: 1px solid rgba(128,128,128,0.16);
        padding: 14px 16px;
        border-radius: 12px;
    }
    .small-note {color: #8a8f98; font-size: 0.88rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def read_csv(path_string: str) -> pd.DataFrame:
    path = Path(path_string)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def read_json(path_string: str) -> dict:
    path = Path(path_string)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def require_file(path: Path, label: str) -> bool:
    if not path.exists():
        st.error(f"Required project file is missing: `{path.relative_to(ROOT)}` ({label}).")
        return False
    return True


def classify_log_s(value: float) -> str:
    if value < -5:
        return "Very low"
    if value < -3:
        return "Low"
    if value < -1:
        return "Moderate"
    return "High"


def section_title(title: str, subtitle: str | None = None):
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def metric_card_row(items):
    cols = st.columns(len(items))
    for col, (label, value, delta) in zip(cols, items):
        col.metric(label, value, delta)


def load_core_dataset():
    path = DATA_AUDITED if DATA_AUDITED.exists() else DATA_RAW
    df = read_csv(str(path))
    if not df.empty and TARGET in df.columns:
        if "solubility_class" not in df.columns:
            df["solubility_class"] = df[TARGET].apply(classify_log_s)
    return df


def load_phase3_metrics():
    metrics = read_csv(str(METRICS_FILE))
    if metrics.empty:
        return metrics
    return metrics


def render_overview():
    section_title(
        "Molecular Solubility Intelligence",
        "An interactive view of the Delaney solubility dataset, baseline ML, graph learning and GAN-generated molecules.",
    )

    dataset = load_core_dataset()
    audit = read_json(str(PHASE1_REPORT))
    gan = read_json(str(PHASE5_REPORT))
    phase6 = read_json(str(ROOT / "results" / "phase6_evaluation_report.json"))
    gnn = read_json(str(PHASE4_METRICS))

    if dataset.empty:
        st.error("Dataset file not found. Expected `data/raw/delaney-processed.csv` or the audited dataset.")
        return

    n = len(dataset)
    mean_log_s = float(dataset[TARGET].mean())
    unique_smiles = int(dataset.get("canonical_smiles", dataset["smiles"]).nunique())

    metric_card_row([
        ("Dataset molecules", f"{n:,}", None),
        ("Unique canonical structures", f"{unique_smiles:,}", None),
        ("Mean measured LogS", f"{mean_log_s:.2f}", None),
        ("GAN molecules evaluated", f"{phase6.get('evaluated_unique_valid_molecules', 0):,}", None),
    ])

    st.subheader("Project pipeline")
    stages = [
        ("01", "Dataset audit", "1,128 molecules"),
        ("02", "Feature engineering", "13 descriptors · 2,048 Morgan bits · 28/7 graph features"),
        ("03", "Baseline models", "Random Forest and XGBoost"),
        ("04", "Dual-head GNN", "Regression + classification"),
        ("05", "Molecular GAN", "500 valid · 286 unique"),
        ("06", "Generated molecule evaluation", "286 evaluated by trained GNN"),
    ]
    cols = st.columns(3)
    for i, (num, name, detail) in enumerate(stages):
        with cols[i % 3]:
            with st.container(border=True):
                st.markdown(f"**{num} · {name}**")
                st.caption(detail)

    st.subheader("Measured solubility distribution")
    counts = dataset["solubility_class"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    chart = px.bar(
        x=counts.index,
        y=counts.values,
        color=counts.index,
        color_discrete_map=CLASS_COLORS,
        labels={"x": "Project-defined category", "y": "Molecule count"},
    )
    chart.update_layout(showlegend=False, height=330, margin=dict(t=20, b=20))
    st.plotly_chart(chart, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Baseline model highlight**")
        if not load_phase3_metrics().empty:
            reg = load_phase3_metrics()
            reg = reg[reg["task"].astype(str).str.lower().eq("regression")]
            if not reg.empty:
                best = reg.sort_values("RMSE").iloc[0]
                st.metric("Lowest baseline RMSE", f"{best['RMSE']:.3f}", str(best["model"]))
        st.caption("Model scores are reported on the project's saved scaffold-aware test split.")
    with c2:
        st.markdown("**GAN generation highlight**")
        if gan:
            st.metric("Novel unique molecules vs training", f"{gan.get('novel_unique_connected_vs_train', 0)} / {gan.get('unique_valid_molecules', 0)}",
                      f"{gan.get('novelty_rate_vs_train_among_unique_connected', 0)*100:.1f}% novelty")
        st.caption("Novelty is calculated against the GAN training split as recorded in the Phase 5 report.")

    with st.expander("Dataset audit details"):
        if audit:
            st.json({
                "rows": audit.get("rows"),
                "valid_rows_with_target": audit.get("valid_rows_with_target"),
                "invalid_smiles": audit.get("invalid_smiles"),
                "unique_canonical_structures": audit.get("unique_canonical_structures"),
                "rows_in_canonical_duplicate_groups": audit.get("rows_in_canonical_duplicate_groups"),
                "classification_bins": audit.get("classification_bins"),
            })



def render_dataset_explorer():
    section_title(
        "Dataset Explorer",
        "Explore measured LogS values, molecular descriptor relationships, and original molecule structures.",
    )
    df = load_core_dataset()
    if df.empty:
        st.error("Dataset file is missing.")
        return

    # Resolve or calculate the key descriptors so the explorer remains usable
    # with either the audited dataset or the original Delaney CSV.
    smiles_col = next((c for c in ["smiles", "SMILES", "canonical_smiles"] if c in df.columns), None)

    def numeric_column(candidates):
        return next((c for c in candidates if c in df.columns), None)

    mw_col = numeric_column(["Molecular Weight", "molecular_weight", "MolWt", "MW"])
    logp_col = numeric_column(["LogP", "logP", "Wildman-Crippen LogP", "MolLogP", "XLogP"])
    tpsa_col = numeric_column(["Polar Surface Area", "TPSA", "tpsa"])
    hbd_col = numeric_column(["Number of H-Bond Donors", "HBD", "hbd"])
    hba_col = numeric_column(["Number of H-Bond Acceptors", "HBA", "hba"])
    rot_col = numeric_column(["Number of Rotatable Bonds", "Rotatable Bonds", "RotBonds"])

    if smiles_col:
        missing = [c for c, col in [("Molecular Weight", mw_col), ("LogP", logp_col),
                                     ("TPSA", tpsa_col), ("HBD", hbd_col),
                                     ("HBA", hba_col), ("Rotatable Bonds", rot_col)] if col is None]
        if missing:
            calculated = []
            for value in df[smiles_col].fillna("").astype(str):
                mol = Chem.MolFromSmiles(value)
                if mol is None:
                    calculated.append({})
                    continue
                calculated.append({
                    "Molecular Weight": Descriptors.MolWt(mol),
                    "LogP": Descriptors.MolLogP(mol),
                    "TPSA": rdMolDescriptors.CalcTPSA(mol),
                    "HBD": Lipinski.NumHDonors(mol),
                    "HBA": Lipinski.NumHAcceptors(mol),
                    "Rotatable Bonds": Lipinski.NumRotatableBonds(mol),
                })
            calculated_df = pd.DataFrame(calculated, index=df.index)
            for name in missing:
                df[name] = calculated_df[name]
            mw_col = mw_col or ("Molecular Weight" if "Molecular Weight" in missing else None)
            logp_col = logp_col or ("LogP" if "LogP" in missing else None)
            tpsa_col = tpsa_col or ("TPSA" if "TPSA" in missing else None)
            hbd_col = hbd_col or ("HBD" if "HBD" in missing else None)
            hba_col = hba_col or ("HBA" if "HBA" in missing else None)
            rot_col = rot_col or ("Rotatable Bonds" if "Rotatable Bonds" in missing else None)

    if "solubility_class" not in df.columns:
        df["solubility_class"] = df[TARGET].apply(classify_log_s)

    st.subheader("Filter the original molecules")
    filter_cols = st.columns(3)
    filtered = df.copy()

    if mw_col:
        values = pd.to_numeric(df[mw_col], errors="coerce").dropna()
        if not values.empty:
            with filter_cols[0]:
                mw_range = st.slider(
                    "Molecular weight (g/mol)",
                    min_value=float(values.min()),
                    max_value=float(values.max()),
                    value=(float(values.min()), float(values.max())),
                )
            numeric_values = pd.to_numeric(filtered[mw_col], errors="coerce")
            filtered = filtered[numeric_values.between(*mw_range)]
    else:
        filter_cols[0].info("Molecular weight descriptor unavailable.")

    if logp_col:
        values = pd.to_numeric(df[logp_col], errors="coerce").dropna()
        if not values.empty:
            with filter_cols[1]:
                logp_range = st.slider(
                    "LogP",
                    min_value=float(values.min()),
                    max_value=float(values.max()),
                    value=(float(values.min()), float(values.max())),
                )
            numeric_values = pd.to_numeric(filtered[logp_col], errors="coerce")
            filtered = filtered[numeric_values.between(*logp_range)]
    else:
        filter_cols[1].info("LogP descriptor unavailable.")

    with filter_cols[2]:
        selected_classes = st.multiselect(
            "Solubility class",
            options=CLASS_NAMES,
            default=CLASS_NAMES,
        )
    filtered = filtered[filtered["solubility_class"].isin(selected_classes)].copy()

    st.caption(f"Showing {len(filtered):,} of {len(df):,} original molecules.")
    left, right = st.columns([1, 2])
    with left:
        st.metric("Filtered molecules", f"{len(filtered):,}")
        st.metric("Mean measured LogS", f"{filtered[TARGET].mean():.3f}" if not filtered.empty else "—")
        st.metric("Median measured LogS", f"{filtered[TARGET].median():.3f}" if not filtered.empty else "—")
        st.metric("Solubility standard deviation", f"{filtered[TARGET].std():.3f}" if len(filtered) > 1 else "—")

    with right:
        st.subheader("Measured LogS distribution")
        hist = px.histogram(
            filtered, x=TARGET, nbins=35, color="solubility_class",
            category_orders={"solubility_class": CLASS_NAMES},
            color_discrete_map=CLASS_COLORS,
        )
        hist.update_layout(height=300, margin=dict(t=15, b=20), legend_title_text="Class")
        st.plotly_chart(hist, use_container_width=True)

    st.subheader("Measured LogS vs molecular descriptors")
    descriptor_options = {}
    for label, col in [
        ("Molecular weight (g/mol)", mw_col),
        ("LogP", logp_col),
        ("Topological polar surface area (TPSA)", tpsa_col),
        ("Hydrogen-bond donors", hbd_col),
        ("Hydrogen-bond acceptors", hba_col),
        ("Rotatable bonds", rot_col),
    ]:
        if col and col in filtered.columns:
            descriptor_options[label] = col

    if descriptor_options and not filtered.empty:
        selected_descriptor_label = st.selectbox(
            "Choose a molecular descriptor",
            list(descriptor_options.keys()),
        )
        selected_descriptor = descriptor_options[selected_descriptor_label]
        plot_df = filtered[[selected_descriptor, TARGET, "solubility_class"]].copy()
        plot_df[selected_descriptor] = pd.to_numeric(plot_df[selected_descriptor], errors="coerce")
        plot_df[TARGET] = pd.to_numeric(plot_df[TARGET], errors="coerce")
        plot_df = plot_df.dropna()
        scatter = px.scatter(
            plot_df,
            x=selected_descriptor,
            y=TARGET,
            color="solubility_class",
            category_orders={"solubility_class": CLASS_NAMES},
            color_discrete_map=CLASS_COLORS,
            hover_data=[selected_descriptor, TARGET],
            opacity=0.72,
            labels={selected_descriptor: selected_descriptor_label, TARGET: "Measured LogS"},
        )
        scatter.update_layout(height=430, margin=dict(t=20, b=20))
        scatter.update_traces(marker=dict(size=8))
        st.plotly_chart(scatter, use_container_width=True)
        if len(plot_df) > 1:
            corr = plot_df[[selected_descriptor, TARGET]].corr().iloc[0, 1]
            st.caption(f"Pearson correlation in the filtered subset: {corr:.3f}. Correlation describes association, not causation.")
    else:
        st.info("No descriptor relationship can be plotted for the current filters.")

    st.subheader(f"Filtered original compounds ({len(filtered):,})")
    display_candidates = [
        "Compound ID", TARGET, "solubility_class", mw_col, logp_col, tpsa_col,
        hbd_col, hba_col, rot_col, smiles_col,
    ]
    display_cols = list(dict.fromkeys(c for c in display_candidates if c and c in filtered.columns))
    if filtered.empty:
        st.info("No molecules match the selected filters. Widen the ranges or select more classes.")
        return

    st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)
    st.download_button(
        "Download filtered dataset",
        filtered[display_cols].to_csv(index=False).encode("utf-8"),
        file_name="filtered_solubility_dataset.csv",
        mime="text/csv",
    )

    st.subheader("Inspect an original molecule")
    if not smiles_col:
        st.warning("The dataset does not contain a SMILES column, so molecular structures cannot be displayed.")
        return

    def molecule_label(index):
        row = filtered.loc[index]
        compound = str(row.get("Compound ID", f"Dataset row {index}"))
        smiles = str(row[smiles_col])
        return f"{compound} · {smiles[:42]}"

    selected_index = st.selectbox(
        "Select a molecule",
        options=filtered.index.tolist(),
        format_func=molecule_label,
    )
    selected_row = filtered.loc[selected_index]
    mol = Chem.MolFromSmiles(str(selected_row[smiles_col]))
    if mol is None:
        st.error("RDKit could not parse the selected molecule's SMILES.")
        return

    structure_col, properties_col = st.columns([1, 1.4])
    with structure_col:
        st.image(Draw.MolToImage(mol, size=(420, 320)), caption="Original molecule structure", use_container_width=False)
    with properties_col:
        st.markdown(f"**Compound:** {selected_row.get('Compound ID', '—')}")
        st.metric("Measured LogS", f"{float(selected_row[TARGET]):.3f}")
        st.markdown(f"**Solubility class:** {selected_row['solubility_class']}")
        st.markdown(f"**SMILES:** `{selected_row[smiles_col]}`")
        prop_cols = st.columns(2)
        for col, label, key in [
            (mw_col, "Molecular weight", "mw"),
            (logp_col, "LogP", "logp"),
            (tpsa_col, "TPSA", "tpsa"),
            (hbd_col, "H-bond donors", "hbd"),
            (hba_col, "H-bond acceptors", "hba"),
            (rot_col, "Rotatable bonds", "rot"),
        ]:
            if col:
                value = pd.to_numeric(pd.Series([selected_row.get(col)]), errors="coerce").iloc[0]
                if pd.notna(value):
                    with prop_cols[0 if key in ("mw", "tpsa", "hba") else 1]:
                        st.write(f"**{label}:** {value:.2f}" if isinstance(value, (float, np.floating)) else f"**{label}:** {value}")

def render_gan_explorer():
    section_title("GAN Molecule Explorer", "Browse unique valid connected molecules generated by the Phase 5 V2 model.")
    gen = read_csv(str(PHASE5_MOLECULES))
    pred = read_csv(str(PHASE6_PREDICTIONS))
    desc = read_csv(str(PHASE6_DESCRIPTORS))
    report = read_json(str(PHASE5_REPORT))
    if gen.empty or pred.empty:
        st.error("Phase 5 or Phase 6 molecule files are missing.")
        return

    # Phase 6 molecule_id follows the order of the Phase 5 unique-valid CSV.
    if "canonical_smiles" in gen.columns:
        merged = gen.merge(pred, left_on="canonical_smiles", right_on="smiles", how="inner")
    else:
        merged = pred.copy()
    if not desc.empty:
        merged = merged.merge(desc.drop(columns=["smiles"], errors="ignore"), on="molecule_id", how="left")

    metric_card_row([
        ("Valid generated samples", f"{report.get('valid_samples', 0):,}", None),
        ("Unique valid molecules", f"{report.get('unique_valid_molecules', len(gen)):,}", None),
        ("Uniqueness", f"{report.get('uniqueness_rate_among_valid', 0)*100:.1f}%", None),
        ("Novel vs training", f"{report.get('novelty_rate_vs_train_among_unique_connected', 0)*100:.1f}%", None),
    ])

    a, b, c = st.columns(3)
    categories = a.multiselect("Predicted category", CLASS_NAMES, default=CLASS_NAMES)
    min_log_s, max_log_s = b.slider("Predicted LogS range", -12.0, 2.0, (-9.0, 1.0), 0.1)
    novel_only = c.checkbox("Novel vs GAN training set only", value=False)

    filtered = merged[merged["predicted_class"].isin(categories)].copy()
    filtered = filtered[filtered["predicted_logS"].between(min_log_s, max_log_s)]
    if novel_only and "novel_vs_train" in filtered.columns:
        filtered = filtered[filtered["novel_vs_train"].astype(bool)]

    show_cols = [c for c in ["molecule_id", "predicted_logS", "predicted_class",
                             "class_head_confidence", "atom_count", "bond_count",
                             "novel_vs_train", "smiles"] if c in filtered.columns]

    # Predicted LogS distribution and its relationship with molecular weight.
    st.subheader("Predicted LogS of GAN-generated molecules")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        distribution = px.histogram(
            merged,
            x="predicted_logS",
            color="predicted_class",
            color_discrete_map=CLASS_COLORS,
            nbins=30,
            title="Predicted LogS distribution",
            labels={"predicted_logS": "GNN-predicted LogS"},
        )
        distribution.update_layout(height=350, margin=dict(t=45, b=25))
        st.plotly_chart(distribution, use_container_width=True)

    # Support the descriptor column names used by different Phase 6 exports.
    molecular_weight_col = next(
        (
            col for col in ["molecular_weight", "MolWt", "Molecular Weight", "molecular weight"]
            if col in merged.columns
        ),
        None,
    )

    with chart_col2:
        if molecular_weight_col:
            mw_plot = merged.dropna(subset=[molecular_weight_col, "predicted_logS"]).copy()
            relationship = px.scatter(
                mw_plot,
                x=molecular_weight_col,
                y="predicted_logS",
                color="predicted_class",
                color_discrete_map=CLASS_COLORS,
                hover_data=[c for c in ["molecule_id", "smiles"] if c in mw_plot.columns],
                title="Predicted LogS vs Molecular Weight",
                labels={
                    molecular_weight_col: "Molecular weight (g/mol)",
                    "predicted_logS": "GNN-predicted LogS",
                },
            )
            relationship.update_traces(marker=dict(size=8, opacity=0.75))
            relationship.update_layout(height=350, margin=dict(t=45, b=25))
            st.plotly_chart(relationship, use_container_width=True)
        else:
            st.warning(
                "Molecular-weight descriptor was not found in the Phase 6 descriptor file."
            )


    st.caption(f"{len(filtered)} molecules match the selected filters.")
    st.dataframe(filtered[show_cols], use_container_width=True, hide_index=True)

    if filtered.empty:
        return

    st.subheader("Inspect a generated molecule")
    options = filtered["molecule_id"].astype(int).tolist()
    selected_id = st.selectbox("Molecule ID", options)
    chosen = filtered[filtered["molecule_id"].astype(int) == int(selected_id)].iloc[0]
    smiles = chosen["smiles"]
    mol = Chem.MolFromSmiles(smiles)

    left, right = st.columns([1, 1.3])
    with left:
        if mol is not None:
            st.image(Draw.MolToImage(mol, size=(480, 340)), caption=f"Molecule {selected_id}")
        st.code(smiles, language="text")
        st.download_button("Download this molecule as SMILES",
                           smiles.encode("utf-8"),
                           file_name=f"molecule_{selected_id}.smi",
                           mime="text/plain")
    with right:
        st.metric("Predicted LogS", f"{chosen['predicted_logS']:.3f}")
        st.metric("GNN classification-head result", str(chosen["predicted_class"]),
                  f"{chosen['class_head_confidence']*100:.1f}% confidence")
        st.write("Category implied by regression:", chosen.get("class_implied_by_predicted_logS", "Not available"))
        for key, label in [("molecular_weight", "Molecular weight"),
                           ("logP", "LogP"), ("TPSA", "TPSA"),
                           ("HBD", "H-bond donors"), ("HBA", "H-bond acceptors"),
                           ("rotatable_bonds", "Rotatable bonds"),
                           ("lipinski_violations", "Lipinski violations")]:
            if key in chosen.index and pd.notna(chosen[key]):
                st.write(f"**{label}:** {chosen[key]}")

    prob_cols = [f"probability_{x.lower().replace(' ', '_')}" for x in CLASS_NAMES]
    if all(c in chosen.index for c in prob_cols):
        prob_df = pd.DataFrame({"Category": CLASS_NAMES, "Probability": [chosen[c] for c in prob_cols]})
        fig = px.bar(prob_df, x="Category", y="Probability", color="Category",
                     color_discrete_map=CLASS_COLORS, text_auto=".2f")
        fig.update_layout(showlegend=False, yaxis_range=[0, 1], height=280)
        st.plotly_chart(fig, use_container_width=True)

    st.info("These are model predictions and heuristic descriptors. They do not establish experimental solubility, safety, or biological activity.")


def load_gnn():
    import torch
    from torch_geometric.loader import DataLoader
    from src.generated_molecule_evaluation import DualHeadGNN

    if not GNN_CHECKPOINT.exists():
        raise FileNotFoundError(f"Missing checkpoint: {GNN_CHECKPOINT}")
    checkpoint = torch.load(GNN_CHECKPOINT, map_location="cpu", weights_only=True)
    model = DualHeadGNN(
        node_dim=int(checkpoint["node_dim"]),
        edge_dim=int(checkpoint["edge_dim"]),
        hidden_dim=int(checkpoint.get("hidden_dim", 128)),
        dropout=float(checkpoint.get("dropout", 0.25)),
        num_classes=int(checkpoint.get("num_classes", 4)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def render_predictor():
    section_title(
        "Predict Solubility",
        "Use the trained Phase 4 dual-head GNN to estimate LogS and solubility class for one or more molecules.",
    )
    st.caption("Inference only: the trained model is loaded from its checkpoint; no model retraining occurs.")

    smiles_text = st.text_area(
        "Molecular SMILES (one molecule per line)",
        value="CCO",
        height=150,
        help="Enter one or more SMILES strings, each on a new line. Example: CCO, CC(=O)O, c1ccccc1.",
        key="predictor_smiles_batch",
    )

    if st.button("Predict molecule properties", type="primary", key="run_batch_prediction"):
        raw_entries = [line.strip() for line in smiles_text.splitlines() if line.strip()]
        if not raw_entries:
            st.warning("Enter at least one SMILES string.")
            return

        # Keep each input once while preserving the order supplied by the user.
        inputs = list(dict.fromkeys(raw_entries))
        try:
            import torch
            from torch_geometric.loader import DataLoader
            from src.generated_molecule_evaluation import molecule_to_graph

            model, checkpoint = load_gnn()
            class_names = list(checkpoint.get("class_names", CLASS_NAMES))
            if len(class_names) != 4:
                class_names = CLASS_NAMES

            predictions = []
            valid_molecules = {}
            invalid_rows = []
            for input_smiles in inputs:
                mol = Chem.MolFromSmiles(input_smiles)
                if mol is None:
                    invalid_rows.append({"Input SMILES": input_smiles, "Status": "Invalid SMILES"})
                    continue
                if mol.GetNumAtoms() > 55:
                    invalid_rows.append({"Input SMILES": input_smiles, "Status": "Exceeds 55-atom model limit"})
                    continue

                canonical = Chem.MolToSmiles(mol, canonical=True)
                graph = molecule_to_graph(mol, 0)
                batch = next(iter(DataLoader([graph], batch_size=1, shuffle=False)))
                with torch.no_grad():
                    reg_scaled, logits = model(batch)
                    predicted_log_s = float(
                        reg_scaled.reshape(-1)[0].item() * float(checkpoint["target_std"])
                        + float(checkpoint["target_mean"])
                    )
                    probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0]

                class_index = int(np.argmax(probabilities))
                classification_category = class_names[class_index]
                regression_category = classify_log_s(predicted_log_s)
                row = {
                    "Input SMILES": input_smiles,
                    "Canonical SMILES": canonical,
                    "Predicted LogS": predicted_log_s,
                    "Regression-derived category": regression_category,
                    "Classification-head category": classification_category,
                    "Classification confidence": float(probabilities[class_index]),
                    "Molecular weight": float(Descriptors.MolWt(mol)),
                    "LogP": float(Descriptors.MolLogP(mol)),
                    "TPSA": float(rdMolDescriptors.CalcTPSA(mol)),
                    "HBD": int(Lipinski.NumHDonors(mol)),
                    "HBA": int(Lipinski.NumHAcceptors(mol)),
                }
                for name, probability in zip(class_names, probabilities):
                    row[f"P({name})"] = float(probability)
                predictions.append(row)
                valid_molecules[input_smiles] = mol

            if not predictions:
                st.error("No valid molecules could be predicted. Check the SMILES strings and try again.")
                if invalid_rows:
                    st.dataframe(pd.DataFrame(invalid_rows), use_container_width=True, hide_index=True)
                return

            results_df = pd.DataFrame(predictions)
            st.success(f"Predictions completed for {len(results_df)} molecule(s).")
            if invalid_rows:
                st.warning(f"Skipped {len(invalid_rows)} invalid or oversized input(s).")
                st.dataframe(pd.DataFrame(invalid_rows), use_container_width=True, hide_index=True)

            st.subheader("Prediction results")
            display_cols = [
                "Input SMILES", "Predicted LogS", "Regression-derived category",
                "Classification-head category", "Classification confidence",
            ]
            st.dataframe(
                results_df[display_cols].style.format({
                    "Predicted LogS": "{:.3f}",
                    "Classification confidence": "{:.1%}",
                }),
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "Download predictions as CSV",
                data=results_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="molecular_solubility_predictions.csv",
                mime="text/csv",
                type="primary",
            )

            st.divider()
            st.subheader("Molecule details")
            selected_smiles = st.selectbox(
                "Choose a successfully predicted molecule",
                options=list(valid_molecules.keys()),
                format_func=lambda value: value if len(value) <= 75 else value[:72] + "...",
            )
            selected_row = results_df.loc[results_df["Input SMILES"] == selected_smiles].iloc[0]
            selected_mol = valid_molecules[selected_smiles]

            structure_col, property_col = st.columns([1, 1.25])
            with structure_col:
                st.image(
                    Draw.MolToImage(selected_mol, size=(480, 340)),
                    caption="2D molecular structure",
                    use_container_width=True,
                )
                st.caption("Canonical SMILES")
                st.code(selected_row["Canonical SMILES"])
            with property_col:
                st.markdown("**Predicted properties**")
                metric_card_row([
                    ("Predicted LogS", f"{selected_row['Predicted LogS']:.3f}", None),
                    ("Molecular weight", f"{selected_row['Molecular weight']:.2f}", None),
                    ("LogP", f"{selected_row['LogP']:.2f}", None),
                ])
                metric_card_row([
                    ("TPSA", f"{selected_row['TPSA']:.2f} Å²", None),
                    ("H-bond donors", f"{int(selected_row['HBD'])}", None),
                    ("H-bond acceptors", f"{int(selected_row['HBA'])}", None),
                ])
                st.write(f"**Regression-derived category:** {selected_row['Regression-derived category']}")
                st.write(
                    f"**Classification-head category:** {selected_row['Classification-head category']} "
                    f"({selected_row['Classification confidence']:.1%} confidence)"
                )

            st.markdown("**Classification-head probabilities**")
            probability_df = pd.DataFrame({
                "Category": class_names,
                "Probability": [selected_row[f"P({name})"] for name in class_names],
            })
            probability_fig = px.bar(
                probability_df,
                x="Category",
                y="Probability",
                color="Category",
                color_discrete_map=CLASS_COLORS,
                text=probability_df["Probability"].map(lambda value: f"{value:.1%}"),
            )
            probability_fig.update_layout(
                showlegend=False,
                yaxis_title="Predicted probability",
                yaxis_tickformat=".0%",
                yaxis_range=[0, 1],
                height=340,
                margin=dict(t=25, b=20),
            )
            st.plotly_chart(probability_fig, use_container_width=True)

            st.markdown("**Why are there two category predictions?**")
            st.markdown(
                "- **Regression-derived category:** the GNN regression head predicts one continuous LogS value. "
                "The dashboard then maps that number into the project’s four fixed LogS bands "
                "(Very low: below −5; Low: −5 to below −3; Moderate: −3 to below −1; High: −1 or above).\n"
                "- **Classification-head category:** a separate GNN output head produces four class scores. "
                "Softmax converts them into the four probabilities shown above, and the category with the "
                "highest probability is selected.\n\n"
                "These heads learn different prediction tasks, so their categories can disagree. The regression-derived "
                "category is a thresholded version of the numeric LogS estimate; it is **not** calculated from the "
                "classification probabilities. The classification-head probabilities are model confidence scores, "
                "not experimentally measured probabilities of solubility."
            )

        except Exception as exc:
            st.exception(exc)


def render_model_performance():
    section_title(
        "Model Performance",
        "Compare baseline ML models and the Phase 4 Dual-Head GNN."
    )

    base = load_phase3_metrics()
    gnn = read_json(str(PHASE4_METRICS))

    if base.empty or not gnn:
        st.error(
            "Model metric files are missing. Check "
            "`results/phase3_model_metrics.csv` and "
            "`results/phase4_gnn_metrics.json`."
        )
        return

    reg = base[
        base["task"].astype(str).str.lower().eq("regression")
    ].copy()

    cls = base[
        base["task"].astype(str).str.lower().eq("classification")
    ].copy()

    # ---------------------------------------------------------
    # BUILD MODEL METRIC TABLES
    # ---------------------------------------------------------
    reg_rows = []

    for _, row in reg.iterrows():
        reg_rows.append({
            "Model": row["model"],
            "R²": float(row["R2"]),
            "MAE": float(row["MAE"]),
            "RMSE": float(row["RMSE"])
        })

    reg_rows.append({
        "Model": "Dual-Head GNN",
        "R²": float(gnn["R2"]),
        "MAE": float(gnn["MAE"]),
        "RMSE": float(gnn["RMSE"])
    })

    reg_df = pd.DataFrame(reg_rows)

    cls_rows = []

    for _, row in cls.iterrows():
        cls_rows.append({
            "Model": row["model"],
            "Accuracy": float(row["Accuracy"]),
            "Macro F1": float(row["Macro_F1"]),
            "Weighted F1": float(row["Weighted_F1"])
        })

    cls_rows.append({
        "Model": "Dual-Head GNN",
        "Accuracy": float(gnn["Accuracy"]),
        "Macro F1": float(gnn["Macro_F1"]),
        "Weighted F1": float(gnn["Weighted_F1"])
    })

    cls_df = pd.DataFrame(cls_rows)

    # ---------------------------------------------------------
    # 1. AUTOMATIC MODEL COMPARISON SUMMARY
    # ---------------------------------------------------------
    st.subheader("Model Comparison Summary")

    best_reg = reg_df.loc[reg_df["RMSE"].idxmin()]
    best_cls = cls_df.loc[cls_df["Macro F1"].idxmax()]

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Best Regression Model",
            str(best_reg["Model"]),
            f"RMSE: {best_reg['RMSE']:.3f}"
        )
        st.caption(
            f"R² = {best_reg['R²']:.3f} | "
            f"MAE = {best_reg['MAE']:.3f}"
        )

    with col2:
        st.metric(
            "Best Classification Model",
            str(best_cls["Model"]),
            f"Macro F1: {best_cls['Macro F1']:.3f}"
        )
        st.caption(
            f"Accuracy = {best_cls['Accuracy']:.3f} | "
            f"Weighted F1 = {best_cls['Weighted F1']:.3f}"
        )

    st.caption(
        "Best regression model is selected by the lowest RMSE. "
        "Best classification model is selected by the highest Macro F1."
    )

    st.divider()

    # ---------------------------------------------------------
    # 2. REGRESSION METRICS
    # ---------------------------------------------------------
    st.subheader("Regression Performance")

    st.caption(
        "Regression models estimate the continuous measured LogS value."
    )

    st.dataframe(
        reg_df.style.format({
            "R²": "{:.3f}",
            "MAE": "{:.3f}",
            "RMSE": "{:.3f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    reg_metric = st.selectbox(
        "Select regression metric",
        ["RMSE", "MAE", "R²"],
        key="reg_metric"
    )

    reg_fig = px.bar(
        reg_df,
        x="Model",
        y=reg_metric,
        color="Model",
        text_auto=".3f",
        title=f"Regression Model Comparison – {reg_metric}"
    )

    reg_fig.update_layout(
        showlegend=False,
        height=350,
        margin=dict(t=50, b=20)
    )

    st.plotly_chart(reg_fig, use_container_width=True)

    # ---------------------------------------------------------
    # 3. CLASSIFICATION METRICS
    # ---------------------------------------------------------
    st.subheader("Classification Performance")

    st.caption(
        "Classification models assign molecules to one of four "
        "project-defined solubility categories."
    )

    st.dataframe(
        cls_df.style.format({
            "Accuracy": "{:.3f}",
            "Macro F1": "{:.3f}",
            "Weighted F1": "{:.3f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    cls_metric = st.selectbox(
        "Select classification metric",
        ["Accuracy", "Macro F1", "Weighted F1"],
        key="cls_metric"
    )

    cls_fig = px.bar(
        cls_df,
        x="Model",
        y=cls_metric,
        color="Model",
        text_auto=".3f",
        title=f"Classification Model Comparison – {cls_metric}"
    )

    cls_fig.update_layout(
        showlegend=False,
        height=350,
        margin=dict(t=50, b=20)
    )

    st.plotly_chart(cls_fig, use_container_width=True)

    # ---------------------------------------------------------
    # 4. METRIC INTERPRETATION
    # ---------------------------------------------------------
    with st.expander("How to interpret these metrics"):
        st.markdown("""
        **R² – Coefficient of Determination**

        - Measures how well the model explains variation in measured LogS.
        - A value closer to 1 indicates better predictive performance.
        - Can be negative when predictions are worse than predicting the test-set mean.

        **MAE – Mean Absolute Error**

        - Average absolute difference between measured and predicted LogS.
        - Lower values indicate more accurate predictions.
        - Expressed in the same units as LogS.

        **RMSE – Root Mean Squared Error**

        - Measures the square root of the average squared prediction error.
        - Lower values indicate better predictions.
        - Penalizes larger errors more strongly than MAE.

        **Accuracy**

        - Proportion of correctly classified molecules.

        **Macro F1**

        - Calculates F1 separately for each category and averages the results.
        - Gives every category equal importance.

        **Weighted F1**

        - Averages category F1 scores while accounting for the number of
          molecules in each category.
        """)

    st.divider()

    # ---------------------------------------------------------
    # 5. LOAD AND MATCH HELD-OUT TEST PREDICTIONS
    # ---------------------------------------------------------
    st.subheader("Held-Out Test Set Analysis")

    baseline_pred = read_csv(str(PHASE3_PREDICTIONS))
    gnn_pred = read_csv(str(PHASE4_PREDICTIONS))

    if baseline_pred.empty or gnn_pred.empty:
        st.error(
            "Prediction files are missing or empty. Check the Phase 3 "
            "and Phase 4 test prediction CSV files."
        )
        return

    def find_column(df, candidates):
        normalized = {
            "".join(
                ch.lower() for ch in str(col) if ch.isalnum()
            ): col
            for col in df.columns
        }

        for candidate in candidates:
            key = "".join(
                ch.lower() for ch in candidate if ch.isalnum()
            )

            if key in normalized:
                return normalized[key]

        return None

    # Find Phase 3 columns.
    baseline_actual_col = find_column(
        baseline_pred,
        ["Actual_LogS", "actual_logS", "measured_logS"]
    )

    rf_col = find_column(
        baseline_pred,
        [
            "RF_Predicted_LogS",
            "Random_Forest_Predicted_LogS",
            "RF_Prediction",
            "Random_Forest_Prediction"
        ]
    )

    xgb_col = find_column(
        baseline_pred,
        [
            "XGB_Predicted_LogS",
            "XGBoost_Predicted_LogS",
            "XGB_Prediction",
            "XGBoost_Prediction"
        ]
    )

    # Find Phase 4 columns.
    gnn_actual_col = find_column(
        gnn_pred,
        ["actual_logS", "Actual_LogS", "measured_logS"]
    )

    gnn_prediction_col = find_column(
        gnn_pred,
        ["predicted_logS", "Predicted_LogS", "GNN_Predicted_LogS"]
    )

    required = [
        baseline_actual_col,
        rf_col,
        xgb_col,
        gnn_actual_col,
        gnn_prediction_col
    ]

    if not all(required):
        st.error(
            "Could not identify all required prediction columns. "
            "Please check the column names in the Phase 3 and Phase 4 CSV files."
        )
        return

    # Prefer row index; use SMILES if row index is unavailable
    # or does not produce matching rows.
    baseline_index = find_column(
        baseline_pred,
        ["row_index", "dataset_index", "index"]
    )

    gnn_index = find_column(
        gnn_pred,
        ["row_index", "dataset_index", "index"]
    )

    baseline_smiles = find_column(
        baseline_pred,
        ["smiles", "canonical_smiles"]
    )

    gnn_smiles = find_column(
        gnn_pred,
        ["smiles", "canonical_smiles"]
    )

    comparison = pd.DataFrame()

    def merge_predictions(left_key, right_key):
        left = baseline_pred[
            [left_key, baseline_actual_col, rf_col, xgb_col]
        ].copy()

        right = gnn_pred[
            [right_key, gnn_actual_col, gnn_prediction_col]
        ].copy()

        left.columns = [
            "join_key",
            "baseline_actual",
            "rf_prediction",
            "xgb_prediction"
        ]

        right.columns = [
            "join_key",
            "gnn_actual",
            "gnn_prediction"
        ]

        return left.merge(
            right,
            on="join_key",
            how="inner",
            validate="one_to_one"
        )

    try:
        if baseline_index and gnn_index:
            comparison = merge_predictions(
                baseline_index,
                gnn_index
            )

        if comparison.empty and baseline_smiles and gnn_smiles:
            comparison = merge_predictions(
                baseline_smiles,
                gnn_smiles
            )

    except Exception as exc:
        st.error(f"Could not match prediction files: {exc}")
        return

    if comparison.empty:
        st.error(
            "Could not match the Phase 3 and Phase 4 test predictions. "
            "A shared row index or SMILES column is required."
        )
        return

    # Convert prediction values to numeric.
    numeric_cols = [
        "baseline_actual",
        "rf_prediction",
        "xgb_prediction",
        "gnn_actual",
        "gnn_prediction"
    ]

    for col in numeric_cols:
        comparison[col] = pd.to_numeric(
            comparison[col],
            errors="coerce"
        )

    comparison = comparison.dropna(subset=numeric_cols).copy()

    if comparison.empty:
        st.error("No valid matched prediction rows remain.")
        return

    # Verify measured LogS values agree between both files.
    if not np.allclose(
        comparison["baseline_actual"].to_numpy(),
        comparison["gnn_actual"].to_numpy(),
        atol=1e-6,
        equal_nan=True
    ):
        st.error(
            "Measured LogS values differ between the Phase 3 and Phase 4 "
            "files. Cannot safely compare these models."
        )
        return

    comparison["actual"] = comparison["baseline_actual"]

    st.success(
        f"Successfully matched {len(comparison)} held-out test molecules "
        "across all three models."
    )

    # ---------------------------------------------------------
    # 6. BUILD LONG-FORM MODEL COMPARISON DATA
    # ---------------------------------------------------------
    model_configs = [
        ("Random Forest", "rf_prediction"),
        ("XGBoost", "xgb_prediction"),
        ("Dual-Head GNN", "gnn_prediction")
    ]

    long_frames = []

    for model_name, prediction_col in model_configs:
        temp = pd.DataFrame({
            "Model": model_name,
            "Measured LogS": comparison["actual"],
            "Predicted LogS": comparison[prediction_col]
        })

        temp["Residual"] = (
            temp["Measured LogS"] - temp["Predicted LogS"]
        )

        temp["Absolute Error"] = temp["Residual"].abs()

        long_frames.append(temp)

    long_df = pd.concat(
        long_frames,
        ignore_index=True
    )

    # ---------------------------------------------------------
    # 7. ACTUAL VS PREDICTED SCATTERPLOTS
    # ---------------------------------------------------------
    st.divider()
    st.subheader("Actual vs Predicted LogS")

    st.caption(
        "All three models are evaluated on the same held-out test molecules. "
        "The dashed diagonal represents perfect predictions."
    )

    all_values = pd.concat([
        long_df["Measured LogS"],
        long_df["Predicted LogS"]
    ]).dropna()

    axis_min = float(all_values.min())
    axis_max = float(all_values.max())

    padding = max(
        (axis_max - axis_min) * 0.05,
        0.1
    )

    axis_min -= padding
    axis_max += padding

    plot_columns = st.columns(3)

    for column, model_name in zip(
        plot_columns,
        ["Random Forest", "XGBoost", "Dual-Head GNN"]
    ):
        with column:
            plot_data = long_df[
                long_df["Model"] == model_name
            ]

            scatter = px.scatter(
                plot_data,
                x="Measured LogS",
                y="Predicted LogS",
                title=model_name
            )

            scatter.update_traces(
                marker=dict(
                    size=8,
                    opacity=0.78
                )
            )

            scatter.add_trace(
                go.Scatter(
                    x=[axis_min, axis_max],
                    y=[axis_min, axis_max],
                    mode="lines",
                    name="Ideal prediction",
                    line=dict(
                        dash="dash",
                        color="gray"
                    ),
                    showlegend=False
                )
            )

            scatter.update_layout(
                height=420,
                margin=dict(
                    l=10,
                    r=10,
                    t=50,
                    b=40
                ),
                xaxis=dict(
                    title="Measured LogS",
                    range=[axis_min, axis_max]
                ),
                yaxis=dict(
                    title="Predicted LogS",
                    range=[axis_min, axis_max],
                    scaleanchor="x",
                    scaleratio=1
                ),
                showlegend=False
            )

            st.plotly_chart(
                scatter,
                use_container_width=True
            )

    # ---------------------------------------------------------
    # 8. RESIDUAL ANALYSIS
    # ---------------------------------------------------------
    st.divider()
    st.subheader("Residual Analysis")

    st.markdown("""
    A residual is the difference between the measured and predicted LogS.

    - **Positive residual:** The model underestimated LogS.
    - **Negative residual:** The model overestimated LogS.
    - **Residual near zero:** The prediction is close to the measured value.
    """)

    residual_fig = px.scatter(
        long_df,
        x="Predicted LogS",
        y="Residual",
        color="Model",
        facet_col="Model",
        facet_col_wrap=3,
        title="Residuals vs Predicted LogS",
        labels={
            "Predicted LogS": "Predicted LogS",
            "Residual": "Residual (Measured − Predicted)"
        }
    )

    residual_fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="gray"
    )

    residual_fig.update_layout(
        height=430,
        showlegend=False,
        margin=dict(t=60, b=30)
    )

    st.plotly_chart(
        residual_fig,
        use_container_width=True
    )

    # Residual summary table.
    residual_summary = (
        long_df.groupby("Model")
        .agg(
            Mean_Residual=("Residual", "mean"),
            Mean_Absolute_Error=("Absolute Error", "mean"),
            Maximum_Absolute_Error=("Absolute Error", "max")
        )
        .reset_index()
    )

    residual_summary.columns = [
        "Model",
        "Mean Residual",
        "Mean Absolute Error",
        "Maximum Absolute Error"
    ]

    st.markdown("**Residual statistics**")

    st.dataframe(
        residual_summary.style.format({
            "Mean Residual": "{:.3f}",
            "Mean Absolute Error": "{:.3f}",
            "Maximum Absolute Error": "{:.3f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    # ---------------------------------------------------------
    # 9. ERROR DISTRIBUTION
    # ---------------------------------------------------------
    st.divider()
    st.subheader("Prediction Error Distribution")

    st.caption(
        "Compare the frequency of absolute prediction errors across models. "
        "A concentration closer to zero indicates smaller errors."
    )

    error_fig = px.histogram(
        long_df,
        x="Absolute Error",
        color="Model",
        barmode="overlay",
        opacity=0.55,
        nbins=30,
        title="Distribution of Absolute Prediction Errors",
        labels={
            "Absolute Error": "Absolute Error in LogS",
            "count": "Number of predictions"
        }
    )

    error_fig.update_layout(
        height=430,
        margin=dict(t=50, b=30)
    )

    st.plotly_chart(
        error_fig,
        use_container_width=True
    )

    # Box plot for error spread.
    box_fig = px.box(
        long_df,
        x="Model",
        y="Absolute Error",
        color="Model",
        points="outliers",
        title="Absolute Error Spread by Model"
    )

    box_fig.update_layout(
        showlegend=False,
        height=380,
        margin=dict(t=50, b=30)
    )

    st.plotly_chart(
        box_fig,
        use_container_width=True
    )

    # ---------------------------------------------------------
    # 10. GNN CONFUSION MATRIX
    # ---------------------------------------------------------
    st.divider()
    st.subheader("Dual-Head GNN Confusion Matrix")

    if PHASE4_CM.exists():
        cm = pd.read_csv(
            PHASE4_CM,
            index_col=0
        )

        heat = px.imshow(
            cm,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="Blues",
            labels={
                "x": "Predicted category",
                "y": "Actual category",
                "color": "Count"
            }
        )

        heat.update_layout(height=430)

        st.plotly_chart(
            heat,
            use_container_width=True
        )

    # ---------------------------------------------------------
    # 11. TRAINING AND EXPERIMENT ANALYSIS
    # ---------------------------------------------------------
    st.divider()
    st.subheader("Training & Experiment Analysis")
    st.caption(
        "Inspect how the graph model learned, how the molecular GAN balanced its two networks, "
        "and which validation checkpoint was retained."
    )

    # ------------------------- GNN ----------------------------
    st.markdown("### Dual-Head GNN training history")
    if PHASE4_HISTORY.exists():
        history = read_csv(str(PHASE4_HISTORY))
        if history.empty:
            st.warning("The GNN training-history CSV exists but contains no rows.")
        else:
            epoch_col = next((c for c in history.columns if c.lower() in {"epoch", "epochs"}), None)
            if epoch_col is None:
                history = history.copy()
                history["Epoch"] = np.arange(1, len(history) + 1)
                epoch_col = "Epoch"

            loss_columns = [
                c for c in history.columns
                if "loss" in c.lower() and pd.api.types.is_numeric_dtype(history[c])
            ]
            train_columns = [c for c in loss_columns if "train" in c.lower()]
            validation_columns = [
                c for c in loss_columns
                if any(token in c.lower() for token in ("val", "valid", "validation"))
            ]

            if loss_columns:
                left, right = st.columns(2)
                with left:
                    train_default = train_columns[0] if train_columns else "— Not available —"
                    train_choice = st.selectbox(
                        "Training loss column",
                        ["— Not available —"] + loss_columns,
                        index=(1 + loss_columns.index(train_default)) if train_default in loss_columns else 0,
                        key="gnn_train_loss_column",
                        help="Choose the loss calculated on the GNN training split.",
                    )
                with right:
                    val_default = validation_columns[0] if validation_columns else "— Not available —"
                    val_choice = st.selectbox(
                        "Validation loss column",
                        ["— Not available —"] + loss_columns,
                        index=(1 + loss_columns.index(val_default)) if val_default in loss_columns else 0,
                        key="gnn_val_loss_column",
                        help="Choose the loss calculated on the held-out validation split.",
                    )

                plot = go.Figure()
                if train_choice != "— Not available —":
                    plot.add_trace(go.Scatter(
                        x=history[epoch_col], y=pd.to_numeric(history[train_choice], errors="coerce"),
                        mode="lines+markers", name=f"Training · {train_choice}"
                    ))
                if val_choice != "— Not available —":
                    plot.add_trace(go.Scatter(
                        x=history[epoch_col], y=pd.to_numeric(history[val_choice], errors="coerce"),
                        mode="lines+markers", name=f"Validation · {val_choice}"
                    ))
                if plot.data:
                    plot.update_layout(
                        title="GNN training vs validation loss",
                        xaxis_title="Epoch", yaxis_title="Loss", height=390,
                        hovermode="x unified", legend_title="Dataset",
                        margin=dict(t=55, b=35),
                    )
                    st.plotly_chart(plot, use_container_width=True)
                else:
                    st.info("Select at least one loss column to display the GNN learning curve.")

                if not train_columns or not validation_columns:
                    st.warning(
                        "The history file does not clearly label both training and validation losses. "
                        "Use the selectors above if both values are present under different column names. "
                        "If the validation loss was never saved during training, it cannot be reconstructed "
                        "from this CSV; the training script must be rerun with validation-loss logging."
                    )

                with st.expander("What the GNN training curves mean"):
                    st.markdown(
                        "- **Training loss** measures the model's error on molecules used to update its weights. "
                        "A falling curve usually means the model is fitting the training data.\n"
                        "- **Validation loss** measures error on a separate validation split that does not update "
                        "the weights. It is the better signal for generalisation during training.\n"
                        "- **Both fall:** learning is improving on both splits.\n"
                        "- **Training falls while validation rises:** the model may be overfitting.\n"
                        "- **Both remain high or flat:** the model may be underfitting, or optimisation may have stalled.\n"
                        "- Compare curves only when they represent the same loss definition and scale."
                    )
                st.caption("Recent training-history rows")
                st.dataframe(history.tail(15), use_container_width=True, hide_index=True)
            else:
                st.warning("No numeric loss columns were found in phase4_training_history.csv.")
    else:
        st.info("GNN training history file is not available.")

    st.divider()

    # ------------------------- GAN ----------------------------
    st.markdown("### Connected molecular GAN training")
    gan_history = read_csv(str(PHASE5_HISTORY))
    if not gan_history.empty:
        if "epoch" not in gan_history.columns:
            gan_history["epoch"] = np.arange(1, len(gan_history) + 1)

        loss_col1, loss_col2 = st.columns(2)
        with loss_col1:
            if "generator_loss" in gan_history.columns:
                generator_fig = px.line(
                    gan_history, x="epoch", y="generator_loss", markers=True,
                    title="Generator loss", labels={"epoch": "Epoch", "generator_loss": "Generator loss"}
                )
                generator_fig.update_layout(height=340, margin=dict(t=50, b=25))
                st.plotly_chart(generator_fig, use_container_width=True)
            else:
                st.warning("generator_loss is missing from the GAN history CSV.")
        with loss_col2:
            if "critic_loss" in gan_history.columns:
                critic_fig = px.line(
                    gan_history, x="epoch", y="critic_loss", markers=True,
                    title="Critic loss (WGAN-GP)", labels={"epoch": "Epoch", "critic_loss": "Critic loss"}
                )
                critic_fig.update_layout(height=340, margin=dict(t=50, b=25))
                st.plotly_chart(critic_fig, use_container_width=True)
            else:
                st.warning("critic_loss is missing from the GAN history CSV.")

        auxiliary = [
            c for c in ["gradient_penalty", "valence_penalty", "count_distribution_loss"]
            if c in gan_history.columns
        ]
        if auxiliary:
            aux_fig = px.line(
                gan_history, x="epoch", y=auxiliary, markers=True,
                title="GAN regularisation components",
                labels={"epoch": "Epoch", "value": "Recorded loss / penalty", "variable": "Component"},
            )
            aux_fig.update_layout(height=350, margin=dict(t=50, b=25), hovermode="x unified")
            st.plotly_chart(aux_fig, use_container_width=True)

        validation_cols = [
            c for c in ["validation_validity_rate", "validation_uniqueness_rate", "validation_connected_rate"]
            if c in gan_history.columns
        ]
        if validation_cols:
            quality_fig = px.line(
                gan_history, x="epoch", y=validation_cols, markers=True,
                title="GAN validation generation quality",
                labels={"epoch": "Epoch", "value": "Rate", "variable": "Validation metric"},
            )
            quality_fig.update_layout(height=350, yaxis_range=[0, 1], margin=dict(t=50, b=25), hovermode="x unified")
            st.plotly_chart(quality_fig, use_container_width=True)

        with st.expander("What the GAN training curves mean"):
            st.markdown(
                "- **Generator loss:** the generator's combined objective. In this project it includes its "
                "adversarial objective plus valence, extra-edge and atom-count-distribution regularisation. "
                "It is not a direct measure of chemical validity.\n"
                "- **Critic loss:** the WGAN-GP critic objective, comparing scores assigned to real and generated "
                "molecular graphs while applying a gradient penalty. The critic is not a sigmoid discriminator "
                "and its output is not a probability.\n"
                "- **Gradient penalty:** encourages the critic to satisfy the gradient constraint used by WGAN-GP.\n"
                "- **Valence penalty:** penalises generated atom/bond combinations that exceed the configured "
                "approximate valence limits.\n"
                "- **Count-distribution loss:** encourages generated molecule sizes to resemble the training-set "
                "atom-count distribution.\n"
                "- **Validation validity / uniqueness / connected rates:** measure decoded sample quality on fixed "
                "validation samples. These are more directly interpretable as generation-quality indicators.\n"
                "GAN losses can oscillate; do not assume that the smallest generator or critic loss automatically "
                "means the best molecular generator."
            )
        st.caption("Recent GAN training-history rows")
        st.dataframe(gan_history.tail(15), use_container_width=True, hide_index=True)
    else:
        st.info("GAN training history file not found: results/phase5_v2_training_history.csv")

    # ------------------- BEST CHECKPOINT ----------------------
    st.markdown("### Best GAN checkpoint")
    best_report_path = ROOT / "results" / "phase5_v2_best_checkpoint_report.json"
    best_report = read_json(str(best_report_path))
    best_checkpoint_path = ROOT / "models" / "phase5_connected_molecular_gan_best.pt"
    checkpoint_exists = best_checkpoint_path.exists()

    if best_report:
        best_epoch = best_report.get("best_epoch", "—")
        best_score = best_report.get("best_validation_score")
        checkpoint_cols = st.columns(4)
        checkpoint_cols[0].metric("Best epoch", str(best_epoch))
        checkpoint_cols[1].metric(
            "Best validation score", f"{float(best_score):.4f}" if isinstance(best_score, (int, float)) else "—"
        )
        checkpoint_cols[2].metric("Epochs completed", str(best_report.get("epochs_completed", "—")))
        checkpoint_cols[3].metric("Checkpoint file", "Available" if checkpoint_exists else "Not found")
        st.caption(
            f"Selected using validation data · Split: {best_report.get('split', 'Not recorded')} · "
            f"Early-stopping patience: {best_report.get('early_stopping_patience', 'Not recorded')}"
        )
        st.code(str(best_checkpoint_path.relative_to(ROOT)), language="text")
        validation_metrics = best_report.get("best_validation_metrics", {})
        if validation_metrics:
            st.markdown("**Best checkpoint validation metrics**")
            st.json(validation_metrics)
    else:
        st.info("Best-checkpoint report not found. Expected results/phase5_v2_best_checkpoint_report.json.")
        st.caption(f"Checkpoint file: {'available' if checkpoint_exists else 'not found'} — {best_checkpoint_path.relative_to(ROOT)}")

    # ------------------ GENERATION STATISTICS -----------------
    st.markdown("### GAN generation statistics")
    generation_report = read_json(str(PHASE5_REPORT))
    if generation_report:
        def _percent(key):
            value = generation_report.get(key)
            return f"{float(value) * 100:.1f}%" if isinstance(value, (int, float)) else "—"

        def _integer(key):
            value = generation_report.get(key)
            return f"{int(value):,}" if isinstance(value, (int, float)) else "—"

        generation_rows = [
            ("Requested samples", _integer("requested_samples")),
            ("Valid samples", _integer("valid_samples")),
            ("Validity rate", _percent("validity_rate")),
            ("Connected valid", _integer("connected_valid_samples")),
            ("Unique valid", _integer("unique_valid_molecules")),
            ("Uniqueness rate", _percent("uniqueness_rate_among_valid")),
            ("Unique connected", _integer("unique_connected_molecules")),
            ("Novel unique vs train", _integer("novel_unique_connected_vs_train")),
            ("Novelty rate vs train", _percent("novelty_rate_vs_train_among_unique_connected")),
        ]
        for start in range(0, len(generation_rows), 3):
            cols = st.columns(3)
            for col, (label, value) in zip(cols, generation_rows[start:start + 3]):
                col.metric(label, value)
        atom_cols = st.columns(2)
        mean_atoms = generation_report.get("mean_atoms_valid")
        median_atoms = generation_report.get("median_atoms_valid")
        atom_cols[0].metric("Mean atoms per valid molecule", f"{float(mean_atoms):.2f}" if isinstance(mean_atoms, (int, float)) else "—")
        atom_cols[1].metric("Median atoms per valid molecule", f"{float(median_atoms):.2f}" if isinstance(median_atoms, (int, float)) else "—")
        st.caption(
            "Validity is RDKit chemical sanitisation; connectedness is a separate graph property. "
            "Uniqueness is measured among valid generated samples. Novelty is measured against the GAN training split."
        )
    else:
        st.info("GAN generation report not found: results/phase5_v2_generation_report.json")




def _format_metric(value, digits=3):
    if value is None:
        return "Not available"
    try:
        number = float(value)
        return f"{number:.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(item).replace("|", "\\|").replace("\n", " ") for item in row) + " |")
    return "\n".join(lines)


def build_project_report():
    """Build a downloadable Markdown report using the project's saved result files."""
    dataset = load_core_dataset()
    baseline = load_phase3_metrics()
    gnn = read_json(str(PHASE4_METRICS))
    audit = read_json(str(PHASE1_REPORT))
    gan = read_json(str(PHASE5_REPORT))
    best_gan = read_json(str(ROOT / "results" / "phase5_v2_best_checkpoint_report.json"))
    phase6 = read_json(str(ROOT / "results" / "phase6_evaluation_report.json"))

    lines = [
        "# Molecular Solubility Intelligence",
        "",
        "## Project summary",
        "This project studies aqueous solubility prediction using the Delaney ESOL dataset, "
        "descriptor-based machine learning, a dual-head graph neural network, and a molecular graph GAN.",
        "",
        "## Six-phase methodology",
        "1. **Dataset audit:** inspect the source dataset, target values, SMILES validity, duplicates and class distribution.",
        "2. **Feature engineering:** calculate molecular descriptors and Morgan fingerprints, and construct graph node/edge features.",
        "3. **Baseline modelling:** train Random Forest and XGBoost models for LogS regression and four-class classification.",
        "4. **Dual-head GNN:** train a graph model with separate continuous LogS regression and solubility-classification heads.",
        "5. **Molecular GAN:** train a generator and WGAN-GP critic to generate molecular graph candidates.",
        "6. **Generated-molecule evaluation:** assess generated structures and use the trained GNN to estimate their LogS and class.",
        "",
        "## Dataset and audit",
        f"- Rows in the dashboard dataset: **{len(dataset):,}**" if not dataset.empty else "- Dataset rows: not available",
        f"- Mean measured LogS: **{dataset[TARGET].mean():.3f}**" if not dataset.empty and TARGET in dataset else "- Mean measured LogS: not available",
        f"- Unique canonical structures (audit report): **{audit.get('unique_canonical_structures', 'Not recorded')}**",
        f"- Invalid SMILES (audit report): **{audit.get('invalid_smiles', 'Not recorded')}**",
        "",
        "## Baseline model metrics",
    ]
    if not baseline.empty:
        headers = [str(c) for c in baseline.columns]
        rows = []
        for _, row in baseline.iterrows():
            rows.append([_format_metric(v) if isinstance(v, (float, np.floating)) else v for v in row.tolist()])
        lines.append(_markdown_table(headers, rows))
    else:
        lines.append("Baseline metric file was not available when this report was generated.")

    lines.extend(["", "## Dual-head GNN metrics"])
    if gnn:
        lines.append(_markdown_table(
            ["Metric", "Saved value"],
            [[key, _format_metric(value) if isinstance(value, (int, float)) else value]
             for key, value in gnn.items()
             if not isinstance(value, (dict, list))]
        ))
    else:
        lines.append("GNN metric JSON was not available when this report was generated.")

    lines.extend(["", "## GAN checkpoint and generation statistics"])
    if best_gan:
        lines.append(_markdown_table(
            ["Checkpoint field", "Saved value"],
            [[key, value] for key, value in best_gan.items()
             if not isinstance(value, (dict, list))]
        ))
        if best_gan.get("best_validation_metrics"):
            lines.extend(["", "**Best checkpoint validation metrics**", "", "```json",
                          json.dumps(best_gan["best_validation_metrics"], indent=2), "```"])
    else:
        lines.append("Best-checkpoint report was not available.")
    if gan:
        lines.extend(["", "**Generation report**", "", _markdown_table(
            ["Statistic", "Saved value"],
            [[key, value] for key, value in gan.items() if not isinstance(value, (dict, list))]
        )])
    else:
        lines.append("GAN generation report was not available.")

    lines.extend(["", "## Generated-molecule evaluation"])
    if phase6:
        lines.append(_markdown_table(
            ["Statistic", "Saved value"],
            [[key, value] for key, value in phase6.items() if not isinstance(value, (dict, list))]
        ))
    else:
        lines.append("Phase 6 evaluation report was not available.")

    lines.extend([
        "",
        "## Key findings",
        "- Baseline models and the dual-head GNN provide complementary reference points for LogS regression and category classification.",
        "- The GAN generation report distinguishes RDKit-validity, graph connectedness, uniqueness and novelty; these are different quality checks.",
        "- Generated molecules are evaluated using model predictions and calculated descriptors, not experimental solubility measurements.",
        "",
        "## Limitations",
        "- The Delaney ESOL dataset is a finite dataset; performance on unrelated chemical spaces may differ.",
        "- Generated molecules do **not** have experimentally measured LogS values in this workflow. Their displayed LogS values and solubility classes are predictions from the trained GNN.",
        "- A valid or connected molecular graph is not proof that a molecule is synthesizable, stable, safe, biologically active or experimentally soluble.",
        "- Novelty is defined relative to the GAN training split and does not establish practical chemical novelty or usefulness.",
        "- Model confidence scores are not experimental probabilities and should not be interpreted as such.",
        "",
        "## Reproducibility note",
        "This report reads the result files currently present in the project `results/` directory. "
        "Missing result files are identified above rather than replaced with estimated values.",
    ])
    return "\n".join(lines)


def render_project_methodology():
    section_title(
        "Project Methodology",
        "A six-phase workflow from the original Delaney ESOL data to the evaluation of GAN-generated molecular candidates.",
    )

    phases = [
        ("01", "Dataset audit",
         "Inspect the Delaney ESOL source data, target values and molecular SMILES. Check missing or invalid entries, canonical duplicates and the distribution of the measured LogS target.",
         "Output: audited dataset and data-quality summary."),
        ("02", "Feature engineering",
         "Represent molecules in complementary ways: physicochemical descriptors, Morgan fingerprints and molecular graphs with atom-level node features and bond-level edge features.",
         "Output: descriptor/fingerprint features and graph-ready molecular data."),
        ("03", "Baseline machine learning",
         "Train Random Forest and XGBoost baselines for continuous LogS regression and four-category solubility classification. Use the saved held-out test results for comparison.",
         "Output: baseline metrics and test-set predictions."),
        ("04", "Dual-head graph neural network",
         "Train a graph neural network that learns from molecular graph structure and has two task-specific outputs: a regression head for LogS and a classification head for the four project-defined solubility classes.",
         "Output: trained GNN checkpoint, training history and held-out evaluation metrics."),
        ("05", "Molecular graph GAN",
         "Train a molecular graph generator with a critic using a WGAN-GP-style objective. Auxiliary penalties encourage plausible atom/bond valence and a useful atom-count distribution.",
         "Output: generated molecular graph candidates, training history and selected validation checkpoint."),
        ("06", "Generated-molecule evaluation",
         "Decode and sanitise generated graphs, assess validity, connectedness, uniqueness and novelty relative to the GAN training split, then estimate properties using the trained dual-head GNN.",
         "Output: generated-molecule descriptors and GNN-predicted LogS/classes."),
    ]
    for number, title, description, output in phases:
        with st.container(border=True):
            left, right = st.columns([0.12, 0.88])
            left.markdown(f"## {number}")
            with right:
                st.markdown(f"### {title}")
                st.write(description)
                st.caption(output)

    st.divider()
    st.subheader("Model architecture")
    st.caption(
        "The baseline models and GNN are trained using representations of the measured dataset. "
        "The GAN is a separate generative branch; its generated candidates are subsequently assessed by the trained GNN."
    )

    # A Plotly-native architecture diagram avoids requiring Graphviz on the user's machine.
    fig = go.Figure()
    nodes = {
        "dataset": (0.50, 0.93, "Delaney ESOL dataset<br>Measured LogS + SMILES"),
        "features": (0.22, 0.72, "Molecular descriptors<br>+ Morgan fingerprints"),
        "graphs": (0.76, 0.72, "Molecular graph features<br>Atom nodes + bond edges"),
        "baseline": (0.22, 0.48, "Random Forest + XGBoost<br>Regression + classification"),
        "gnn": (0.76, 0.48, "Dual-head GNN<br>LogS regression + class head"),
        "gan": (0.50, 0.24, "Molecular graph GAN<br>Generator + WGAN-GP critic"),
        "evaluation": (0.50, 0.045, "Generated-molecule evaluation<br>Validity · uniqueness · novelty · GNN predictions"),
    }
    edges = [
        ("dataset", "features"), ("dataset", "graphs"),
        ("features", "baseline"), ("graphs", "gnn"),
        ("gnn", "evaluation"), ("gan", "evaluation"),
        ("dataset", "gan"),
    ]
    for source, target in edges:
        x0, y0, _ = nodes[source]
        x1, y1, _ = nodes[target]
        fig.add_annotation(
            x=x1, y=y1 + (0.055 if y1 < y0 else -0.055), ax=x0, ay=y0,
            xref="x", yref="y", axref="x", ayref="y",
            text="", showarrow=True, arrowhead=2, arrowsize=1.1,
            arrowwidth=1.5, arrowcolor="#8292a6",
        )
    for key, (x, y, label) in nodes.items():
        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode="markers+text",
            text=[label], textposition="middle center",
            marker=dict(symbol="square", size=1, opacity=0),
            textfont=dict(size=12, color="#1f2937"),
            hoverinfo="skip", showlegend=False,
        ))
    # Draw rounded-looking node panels behind the labels.
    for key, (x, y, _) in nodes.items():
        fig.add_shape(
            type="rect", x0=x - 0.17, x1=x + 0.17,
            y0=y - 0.065, y1=y + 0.065,
            line=dict(color="#8292a6", width=1.4),
            fillcolor="#eaf0f6", layer="below",
        )
    fig.update_layout(
        height=690, margin=dict(l=20, r=20, t=25, b=20),
        xaxis=dict(visible=False, range=[0, 1], fixedrange=True),
        yaxis=dict(visible=False, range=[-0.06, 1.02], fixedrange=True),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.subheader("Limitations and interpretation")
    st.warning(
        "Generated molecules have GNN-predicted LogS values, not experimentally measured LogS values. "
        "The predictions are model estimates and must not be presented as experimental results."
    )
    st.markdown(
        "- **No experimental labels for generated structures:** the GAN-generated molecules are not part of the measured ESOL dataset. Their LogS values are inferred by the trained GNN.\n"
        "- **Validity is not synthesizability:** RDKit sanitisation and graph connectedness are structural checks, not laboratory confirmation.\n"
        "- **Novelty is relative:** novelty is assessed against the GAN training split used by this project.\n"
        "- **Dataset coverage:** the ESOL dataset is limited in size and chemical diversity, so out-of-distribution performance is uncertain.\n"
        "- **Predictions are not guarantees:** classification confidence and predicted descriptors do not establish solubility, safety, biological activity or experimental feasibility."
    )

    st.divider()
    st.subheader("Download project report")
    st.write(
        "Download a Markdown report containing the six-phase methodology, saved baseline and GNN metrics, "
        "GAN checkpoint/generation statistics, Phase 6 evaluation results and limitations."
    )
    report_text = build_project_report()
    st.download_button(
        "Download project report (.md)",
        data=report_text.encode("utf-8"),
        file_name="molecular_solubility_project_report.md",
        mime="text/markdown",
        type="primary",
        key="download_methodology_report",
    )



def main():
    with st.sidebar:
        st.markdown("## 🧪 Solubility ML")
        st.caption("Molecular Solubility Intelligence")
        page = st.radio(
            "Navigate",
            ["Overview", "Project Methodology", "Dataset Explorer", "Model Performance", "GAN Molecule Explorer", "Predict Solubility"],
        )
        st.divider()
        st.caption("Delaney ESOL · Dual-head GNN · Molecular GAN")
        st.caption("Local inference · CPU compatible")

    if page == "Overview":
        render_overview()
    elif page == "Project Methodology":
        render_project_methodology()
    elif page == "Dataset Explorer":
        render_dataset_explorer()
    elif page == "Model Performance":
        render_model_performance()
    elif page == "GAN Molecule Explorer":
        render_gan_explorer()
    elif page == "Predict Solubility":
        render_predictor()

    st.divider()
    st.caption("Research / portfolio demonstration. Model estimates require experimental validation.")


if __name__ == "__main__":
    main()
