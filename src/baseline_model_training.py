
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBRegressor, XGBClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------
# 1. PATHS AND SETTINGS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "models"

DESCRIPTOR_FILE = DATA_DIR / "molecular_descriptors.csv"
FINGERPRINT_FILE = DATA_DIR / "morgan_fingerprints.csv"

TARGET_COL = "measured log solubility in mols per litre"

TEST_SIZE = 0.20
RANDOM_STATE = 42

CLASS_NAMES = {
    0: "Very low",
    1: "Low",
    2: "Moderate",
    3: "High",
}


# ---------------------------------------------------------
# 2. SOLUBILITY CLASSIFICATION
# ---------------------------------------------------------

def create_solubility_class(log_s):
    if log_s < -5:
        return 0
    elif log_s < -3:
        return 1
    elif log_s < -1:
        return 2
    else:
        return 3


# ---------------------------------------------------------
# 3. SCAFFOLD GROUPS
# ---------------------------------------------------------

def get_scaffold(smiles):
    mol = Chem.MolFromSmiles(str(smiles))

    if mol is None:
        raise ValueError(f"Invalid SMILES encountered: {smiles}")

    scaffold = MurckoScaffold.GetScaffoldForMol(mol)

    scaffold_smiles = Chem.MolToSmiles(
        scaffold,
        canonical=True
    )

    # Acyclic molecules can have empty scaffolds.
    # Use their canonical molecular structure as the group.
    if not scaffold_smiles:
        scaffold_smiles = Chem.MolToSmiles(
            mol,
            canonical=True
        )

    return scaffold_smiles


# ---------------------------------------------------------
# 4. LOAD AND PREPARE DATA
# ---------------------------------------------------------

def load_data():

    if not DESCRIPTOR_FILE.exists():
        raise FileNotFoundError(
            f"Missing file: {DESCRIPTOR_FILE}"
        )

    if not FINGERPRINT_FILE.exists():
        raise FileNotFoundError(
            f"Missing file: {FINGERPRINT_FILE}"
        )

    descriptors = pd.read_csv(DESCRIPTOR_FILE)
    fingerprints = pd.read_csv(FINGERPRINT_FILE)

    # Join using original row index to preserve alignment.
    df = descriptors.merge(
        fingerprints,
        on=["row_index", "Compound ID"],
        how="inner",
        validate="one_to_one"
    )

    if df.empty:
        raise ValueError("No matching rows between feature files.")

    if df[TARGET_COL].isna().any():
        raise ValueError("Missing regression target values.")

    # Classification target
    df["solubility_class"] = (
        df[TARGET_COL].apply(create_solubility_class)
    )

    # Exclude identifiers, text, and targets from features.
    excluded_columns = [
        "row_index",
        "Compound ID",
        "smiles",
        TARGET_COL,
        "solubility_class",
    ]

    feature_columns = [
        col for col in df.columns
        if col not in excluded_columns
    ]

    X = df[feature_columns].copy()

    # Ensure every feature is numeric.
    X = X.apply(pd.to_numeric, errors="coerce")

    if X.isna().any().any():
        raise ValueError(
            "Missing or non-numeric values found in features. "
            "Inspect the Phase 2 output before training."
        )

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Infinite values found in feature matrix.")

    y_regression = df[TARGET_COL].to_numpy(dtype=float)
    y_classification = df["solubility_class"].to_numpy(dtype=int)

    return df, X, y_regression, y_classification, feature_columns


# ---------------------------------------------------------
# 5. SCAFFOLD-BASED TRAIN/TEST SPLIT
# ---------------------------------------------------------

def scaffold_split(df, y_classification):

    groups = np.array([
        get_scaffold(smiles)
        for smiles in df["smiles"]
    ])

    splitter = GroupShuffleSplit(
        n_splits=100,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    # Prefer a split where all four classes are represented
    # in both training and test sets.
    fallback = None

    for train_idx, test_idx in splitter.split(
        np.zeros(len(df)),
        y_classification,
        groups
    ):
        fallback = (train_idx, test_idx)

        train_classes = set(y_classification[train_idx])
        test_classes = set(y_classification[test_idx])

        if (
            train_classes == set(CLASS_NAMES)
            and test_classes == set(CLASS_NAMES)
        ):
            print("Found a scaffold split containing all classes.")
            return train_idx, test_idx, groups

    if fallback is None:
        raise RuntimeError("Unable to create a scaffold split.")

    train_idx, test_idx = fallback

    if set(y_classification[train_idx]) != set(CLASS_NAMES):
        raise RuntimeError(
            "The scaffold split did not place all four classes "
            "in the training set. Review the dataset or split strategy."
        )

    print(
        "Warning: The test set does not contain all four classes. "
        "Metrics for absent classes will be zero or undefined."
    )

    return train_idx, test_idx, groups


# ---------------------------------------------------------
# 6. REGRESSION EVALUATION
# ---------------------------------------------------------

def evaluate_regression(name, model, X_test, y_test):

    predictions = model.predict(X_test)

    metrics = {
        "model": name,
        "task": "Regression",
        "R2": r2_score(y_test, predictions),
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(
            mean_squared_error(y_test, predictions)
        ),
    }

    print(f"\n{name} - Regression")
    print(f"R²:   {metrics['R2']:.4f}")
    print(f"MAE:  {metrics['MAE']:.4f}")
    print(f"RMSE: {metrics['RMSE']:.4f}")

    return metrics, predictions


# ---------------------------------------------------------
# 7. CLASSIFICATION EVALUATION
# ---------------------------------------------------------

def evaluate_classification(
    name,
    model,
    X_test,
    y_test
):

    predictions = model.predict(X_test)

    metrics = {
        "model": name,
        "task": "Classification",
        "Accuracy": accuracy_score(y_test, predictions),
        "Macro_F1": f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        ),
        "Weighted_F1": f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        ),
    }

    print(f"\n{name} - Classification")
    print(f"Accuracy:   {metrics['Accuracy']:.4f}")
    print(f"Macro F1:   {metrics['Macro_F1']:.4f}")
    print(f"Weighted F1: {metrics['Weighted_F1']:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1, 2, 3],
            target_names=[
                CLASS_NAMES[i] for i in range(4)
            ],
            zero_division=0
        )
    )

    return metrics, predictions


# ---------------------------------------------------------
# 8. MAIN TRAINING PIPELINE
# ---------------------------------------------------------

def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading molecular features...")

    df, X, y_reg, y_cls, feature_columns = load_data()

    print(f"Total molecules: {len(df)}")
    print(f"Total input features: {X.shape[1]}")

    print("\nClassification distribution:")
    print(
        df["solubility_class"]
        .map(CLASS_NAMES)
        .value_counts()
    )

    train_idx, test_idx, groups = scaffold_split(
        df,
        y_cls
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_reg_train = y_reg[train_idx]
    y_reg_test = y_reg[test_idx]

    y_cls_train = y_cls[train_idx]
    y_cls_test = y_cls[test_idx]

    print("\nScaffold split:")
    print(f"Training molecules: {len(train_idx)}")
    print(f"Testing molecules:  {len(test_idx)}")
    print(f"Unique scaffolds:   {len(set(groups))}")
    print(
        "Scaffolds shared between train and test:",
        len(set(groups[train_idx]) & set(groups[test_idx]))
    )

    metrics_list = []

    # -----------------------------------------------------
    # RANDOM FOREST REGRESSION
    # -----------------------------------------------------

    print("\nTraining Random Forest Regressor...")

    rf_reg = RandomForestRegressor(
        n_estimators=400,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    rf_reg.fit(X_train, y_reg_train)

    metrics, rf_reg_predictions = evaluate_regression(
        "Random Forest",
        rf_reg,
        X_test,
        y_reg_test
    )

    metrics_list.append(metrics)

    joblib.dump(
        rf_reg,
        MODEL_DIR / "random_forest_regressor.pkl"
    )

    # -----------------------------------------------------
    # XGBOOST REGRESSION
    # -----------------------------------------------------

    print("\nTraining XGBoost Regressor...")

    xgb_reg = XGBRegressor(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    xgb_reg.fit(X_train, y_reg_train)

    metrics, xgb_reg_predictions = evaluate_regression(
        "XGBoost",
        xgb_reg,
        X_test,
        y_reg_test
    )

    metrics_list.append(metrics)

    joblib.dump(
        xgb_reg,
        MODEL_DIR / "xgboost_regressor.pkl"
    )

    # -----------------------------------------------------
    # RANDOM FOREST CLASSIFICATION
    # -----------------------------------------------------

    print("\nTraining Random Forest Classifier...")

    rf_cls = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    rf_cls.fit(X_train, y_cls_train)

    metrics, rf_cls_predictions = evaluate_classification(
        "Random Forest",
        rf_cls,
        X_test,
        y_cls_test
    )

    metrics_list.append(metrics)

    joblib.dump(
        rf_cls,
        MODEL_DIR / "random_forest_classifier.pkl"
    )

    # -----------------------------------------------------
    # XGBOOST CLASSIFICATION
    # -----------------------------------------------------

    print("\nTraining XGBoost Classifier...")

    xgb_cls = XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=4,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_cls_train
    )

    xgb_cls.fit(
        X_train,
        y_cls_train,
        sample_weight=sample_weights
    )

    metrics, xgb_cls_predictions = evaluate_classification(
        "XGBoost",
        xgb_cls,
        X_test,
        y_cls_test
    )

    metrics_list.append(metrics)

    joblib.dump(
        xgb_cls,
        MODEL_DIR / "xgboost_classifier.pkl"
    )

    # -----------------------------------------------------
    # SAVE RESULTS
    # -----------------------------------------------------

    metrics_df = pd.DataFrame(metrics_list)

    metrics_df.to_csv(
        RESULTS_DIR / "phase3_model_metrics.csv",
        index=False
    )

    predictions_df = pd.DataFrame({
        "row_index": df.iloc[test_idx]["row_index"].to_numpy(),
        "Compound ID": df.iloc[test_idx]["Compound ID"].to_numpy(),
        "Actual_LogS": y_reg_test,
        "RF_Predicted_LogS": rf_reg_predictions,
        "XGB_Predicted_LogS": xgb_reg_predictions,
        "Actual_Class": y_cls_test,
        "RF_Predicted_Class": rf_cls_predictions,
        "XGB_Predicted_Class": xgb_cls_predictions,
    })

    predictions_df.to_csv(
        RESULTS_DIR / "phase3_test_predictions.csv",
        index=False
    )

    split_df = pd.DataFrame({
        "row_index": df["row_index"],
        "scaffold": groups,
        "split": [
            "train" if i in set(train_idx) else "test"
            for i in range(len(df))
        ]
    })

    split_df.to_csv(
        RESULTS_DIR / "phase3_scaffold_split.csv",
        index=False
    )

    report = {
        "total_molecules": int(len(df)),
        "feature_count": int(X.shape[1]),
        "training_molecules": int(len(train_idx)),
        "testing_molecules": int(len(test_idx)),
        "unique_scaffolds": int(len(set(groups))),
        "scaffold_overlap": int(
            len(set(groups[train_idx]) & set(groups[test_idx]))
        ),
        "classification_thresholds": {
            "very_low": "LogS < -5",
            "low": "-5 <= LogS < -3",
            "moderate": "-3 <= LogS < -1",
            "high": "LogS >= -1"
        },
        "esol_prediction_used_as_feature": False,
    }

    with open(
        RESULTS_DIR / "phase3_training_report.json",
        "w"
    ) as f:
        json.dump(report, f, indent=4)

    print("\nPHASE 3 COMPLETED")
    print("-----------------")
    print(metrics_df.to_string(index=False))

    print("\nSaved models in:", MODEL_DIR)
    print("Saved metrics in:", RESULTS_DIR)


if __name__ == "__main__":
    main()
