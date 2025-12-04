"""Train binary classification models to predict disaster assistance eligibility.

Target: Whether a census tract receives ANY FEMA Individual Assistance claims (yes/no)

This approach is more appropriate than regression given:
- 72.5% of tracts have zero claims (zero-inflated distribution)
- Social vulnerability alone has weak correlation with claim amounts
- Binary outcome is more interpretable for policy

Algorithms:
- KNeighborsClassifier
- DecisionTreeClassifier
- RandomForestClassifier
- BaggingClassifier (with decision tree base)

Outputs:
- docs/binary_model_performance.csv
- docs/binary_model_performance.md
- docs/binary_best_params.json
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    classification_report
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
DOCS_DIR = REPO_ROOT / "docs"

TARGET_BINARY = "has_claims"  # 1 if fema_claims_total > 0, else 0
TARGET_RAW = "fema_claims_total"

EXCLUDE_COLUMNS = {
    # Target variables
    "fema_claims_total_log1p",
    "fema_claims_total",
    "fema_claims_pc",
    "population_for_pc",

    # Identifiers
    "tract_geoid",
    "disasterNumber",
    "state_abbr",
    "county_name",
    "acs_state_fips",
    "state_fips",
    "coverage_label",

    # Deprecated hazard placeholders
    "max_wind_mph",
    "total_rainfall_in",
    "min_distance_km",
    "pct_floodplain",

    # Historical features (mostly missing)
    "prior_claims_mean",
    "prior_applications_mean",
    "years_since_last_disaster",

    # DATA LEAKAGE FEATURES
    "fema_claims_mean",
    "applications",
    "tsa_eligible_rate",
    "owner_rate",
    "renter_rate",
}


@dataclass
class TrainConfig:
    dataset_path: Path = PROCESSED_DIR / "tract_storm_features.csv"
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 3
    n_jobs: int = -1


@dataclass
class ModelSpec:
    name: str
    baseline_model: object
    param_grid: Dict


def load_and_prepare_data(config: TrainConfig):
    """Load dataset and create binary target."""

    print("Loading dataset...")
    df = pd.read_csv(config.dataset_path)
    print(f"  Loaded {len(df):,} records")

    # Create binary target
    df[TARGET_BINARY] = (df[TARGET_RAW] > 0).astype(int)

    print(f"\nClass distribution:")
    print(f"  No claims (0): {(df[TARGET_BINARY] == 0).sum():,} ({(df[TARGET_BINARY] == 0).mean()*100:.1f}%)")
    print(f"  Has claims (1): {(df[TARGET_BINARY] == 1).sum():,} ({(df[TARGET_BINARY] == 1).mean()*100:.1f}%)")

    # Extract features
    feature_cols = [c for c in df.columns if c not in EXCLUDE_COLUMNS and c != TARGET_BINARY]

    X = df[feature_cols]
    y = df[TARGET_BINARY]

    print(f"\nFeatures: {len(feature_cols)}")

    return X, y, feature_cols


def create_pipeline(model, scale=True):
    """Create sklearn pipeline with imputation and optional scaling."""

    steps = [
        ("imputer", SimpleImputer(strategy="median")),
    ]

    if scale:
        steps.append(("scaler", StandardScaler()))

    steps.append(("model", model))

    return Pipeline(steps)


def evaluate_model(model, X_test, y_test, model_name: str, phase: str):
    """Evaluate classification model and return metrics."""

    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": model_name,
        "phase": phase,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "auc_roc": roc_auc_score(y_test, y_pred_proba),
    }

    return metrics


def train_and_evaluate(
    model_spec: ModelSpec,
    X_train, X_test, y_train, y_test,
    config: TrainConfig
):
    """Train baseline and tuned versions of a model."""

    print(f"\n{'='*70}")
    print(f"Training {model_spec.name}...")
    print(f"{'='*70}")

    results = []
    best_params = {}

    # 1. Baseline model
    print("\n1. Baseline model...")

    scale = model_spec.name in ["KNN"]  # Only scale for distance-based models
    baseline_pipe = create_pipeline(model_spec.baseline_model, scale=scale)
    baseline_pipe.fit(X_train, y_train)

    baseline_metrics = evaluate_model(
        baseline_pipe, X_test, y_test,
        model_spec.name.lower().replace(" ", "_"),
        "baseline"
    )
    results.append(baseline_metrics)

    print(f"   Accuracy: {baseline_metrics['accuracy']:.4f}")
    print(f"   AUC-ROC: {baseline_metrics['auc_roc']:.4f}")
    print(f"   F1: {baseline_metrics['f1']:.4f}")

    # 2. Tuned model with GridSearchCV
    print("\n2. Hyperparameter tuning...")

    tuned_pipe = create_pipeline(model_spec.baseline_model, scale=scale)

    grid_search = GridSearchCV(
        tuned_pipe,
        param_grid={"model__" + k: v for k, v in model_spec.param_grid.items()},
        cv=config.cv_folds,
        scoring="roc_auc",
        n_jobs=config.n_jobs,
        verbose=0
    )

    grid_search.fit(X_train, y_train)

    tuned_metrics = evaluate_model(
        grid_search.best_estimator_, X_test, y_test,
        model_spec.name.lower().replace(" ", "_"),
        "tuned"
    )
    results.append(tuned_metrics)

    best_params[model_spec.name] = grid_search.best_params_

    print(f"   Best params: {grid_search.best_params_}")
    print(f"   Accuracy: {tuned_metrics['accuracy']:.4f}")
    print(f"   AUC-ROC: {tuned_metrics['auc_roc']:.4f}")
    print(f"   F1: {tuned_metrics['f1']:.4f}")

    return results, best_params


def main():
    """Main training pipeline."""

    print("="*70)
    print("BINARY CLASSIFICATION: Disaster Assistance Eligibility")
    print("="*70)

    config = TrainConfig()

    # Load data
    X, y, feature_cols = load_and_prepare_data(config)

    # Train/test split
    print(f"\nSplitting data (test_size={config.test_size})...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y
    )

    print(f"  Train: {len(X_train):,} samples")
    print(f"  Test: {len(X_test):,} samples")

    # Model specifications
    models = [
        ModelSpec(
            name="KNN",
            baseline_model=KNeighborsClassifier(),
            param_grid={
                "n_neighbors": [3, 5, 7, 9],
                "weights": ["uniform", "distance"]
            }
        ),
        ModelSpec(
            name="Decision Tree",
            baseline_model=DecisionTreeClassifier(random_state=config.random_state),
            param_grid={
                "max_depth": [5, 10, 15, None],
                "min_samples_split": [2, 5, 10],
                "class_weight": [None, "balanced"]
            }
        ),
        ModelSpec(
            name="Random Forest",
            baseline_model=RandomForestClassifier(random_state=config.random_state),
            param_grid={
                "n_estimators": [50, 100],
                "max_depth": [10, 20, None],
                "min_samples_split": [2, 5],
                "class_weight": [None, "balanced"]
            }
        ),
        ModelSpec(
            name="Bagging",
            baseline_model=BaggingClassifier(
                estimator=DecisionTreeClassifier(max_depth=10),
                random_state=config.random_state
            ),
            param_grid={
                "n_estimators": [10, 20, 30],
                "max_samples": [0.5, 0.7, 1.0]
            }
        ),
    ]

    # Train all models
    all_results = []
    all_best_params = {}

    for model_spec in models:
        results, best_params = train_and_evaluate(
            model_spec, X_train, X_test, y_train, y_test, config
        )
        all_results.extend(results)
        all_best_params.update(best_params)

    # Save results
    results_df = pd.DataFrame(all_results)

    # CSV output
    csv_path = DOCS_DIR / "binary_model_performance.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"\n✅ Saved: {csv_path}")

    # Markdown output
    md_path = DOCS_DIR / "binary_model_performance.md"
    with open(md_path, "w") as f:
        f.write("# Binary Classification Model Performance\n\n")
        f.write("**Task**: Predict whether a census tract receives ANY disaster assistance (yes/no)\n\n")
        f.write(f"- Dataset: {config.dataset_path.name}\n")
        f.write(f"- Train/Test Split: {100*(1-config.test_size):.0f}/{100*config.test_size:.0f} (stratified random)\n")
        f.write(f"- Class distribution: 72.5% no claims, 27.5% has claims\n\n")
        f.write(results_df.to_markdown(index=False))
        f.write("\n")

    print(f"✅ Saved: {md_path}")

    # Best parameters JSON
    json_path = DOCS_DIR / "binary_best_params.json"
    with open(json_path, "w") as f:
        json.dump(all_best_params, f, indent=2)

    print(f"✅ Saved: {json_path}")

    # Summary
    print(f"\n{'='*70}")
    print("TRAINING COMPLETE")
    print(f"{'='*70}")

    best_model = results_df.loc[results_df["auc_roc"].idxmax()]
    print(f"\nBest model: {best_model['model']} ({best_model['phase']})")
    print(f"  Accuracy: {best_model['accuracy']:.4f}")
    print(f"  AUC-ROC: {best_model['auc_roc']:.4f}")
    print(f"  F1 Score: {best_model['f1']:.4f}")
    print(f"  Precision: {best_model['precision']:.4f}")
    print(f"  Recall: {best_model['recall']:.4f}")


if __name__ == "__main__":
    main()
