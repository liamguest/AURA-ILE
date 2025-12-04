"""Fairness Diagnostics for AURA Model

Analyzes model predictions across protected demographic groups to identify
potential biases and ensure equitable vulnerability assessment.

Protected attributes analyzed:
- Race/ethnicity (pct_black, pct_hispanic)
- Economic status (median_household_income, pct_poverty)
- Age (pct_elderly)
- Housing vulnerability (pct_mobile_homes, pct_crowded_housing)

Fairness metrics:
- Prediction parity: Do similar tracts get similar predictions regardless of demographics?
- Error parity: Are prediction errors evenly distributed across groups?
- False positive/negative rates: Does the model systematically over/under-predict for certain groups?

Outputs:
- figures/fairness_prediction_by_group.png: Prediction distributions by demographic group
- figures/fairness_error_by_group.png: Prediction error distributions
- figures/fairness_income_race_interaction.png: Interaction effects
- results/fairness_metrics.csv: Quantitative fairness metrics
- results/fairness_subgroup_performance.csv: Performance by demographic subgroup
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sys
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Paths
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "processed"
DOCS_DIR = REPO_ROOT / "docs"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

sys.path.append(str(Path(__file__).resolve().parent))
from train_tract_storm_models import (  # type: ignore
    TARGET_LOG,
    TARGET_RAW,
    EXCLUDE_COLUMNS,
    DEFAULT_HOLDOUT_DISASTERS,
    add_historical_fema_features,
    make_preprocessor,
    split_by_disaster,
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_aura_data() -> pd.DataFrame:
    """Load AURA dataset"""
    dataset_path = DATA_DIR / "tract_storm_features_with_physical.csv"
    df = pd.read_csv(dataset_path)
    df = add_historical_fema_features(df)
    return df


def train_and_predict(df: pd.DataFrame) -> pd.DataFrame:
    """Train AURA model and generate predictions"""

    print("\n1. Training AURA model...")

    # Build features
    feature_cols = [col for col in df.columns if col not in EXCLUDE_COLUMNS]
    train_df, test_df = split_by_disaster(
        df,
        holdout_disasters=DEFAULT_HOLDOUT_DISASTERS,
        temporal_split=True,
    )

    X_train = train_df[feature_cols]
    y_train_log = train_df[TARGET_LOG]
    X_test = test_df[feature_cols]
    y_test_raw = test_df[TARGET_RAW]

    # Load best params
    best_params_path = DOCS_DIR / "tract_storm_best_params.json"
    with open(best_params_path, "r") as f:
        all_params = json.load(f)

    rf_params = all_params.get("random_forest", {})
    model_params = {
        k.replace("model__", ""): v
        for k, v in rf_params.items()
        if k.startswith("model__")
    }

    if not model_params:
        model_params = {
            "n_estimators": 200,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
            "random_state": 42,
        }
    else:
        model_params["random_state"] = 42

    # Build pipeline
    preprocessor = make_preprocessor(feature_cols)

    model = RandomForestRegressor(**model_params)
    pipeline = Pipeline([("preprocess", preprocessor), ("model", model)])

    # Train on pre-Ida disasters only
    pipeline.fit(X_train, y_train_log)

    # Generate predictions on held-out Hurricane Ida
    y_pred_log = pipeline.predict(X_test)
    y_pred_raw = np.expm1(y_pred_log)

    # Add to dataframe
    df_with_preds = test_df.copy()
    df_with_preds["predicted_claims"] = y_pred_raw
    df_with_preds["predicted_claims_log"] = y_pred_log
    df_with_preds["prediction_error"] = df_with_preds[TARGET_RAW] - df_with_preds["predicted_claims"]
    df_with_preds["prediction_error_pct"] = (
        df_with_preds["prediction_error"] / (df_with_preds[TARGET_RAW] + 1)
    ) * 100

    # Calculate absolute and squared errors
    df_with_preds["abs_error"] = np.abs(df_with_preds["prediction_error"])
    df_with_preds["squared_error"] = df_with_preds["prediction_error"] ** 2

    print(f"   Hold-out R² (Ida) = {r2_score(y_test_raw, y_pred_raw):.4f}")

    return df_with_preds


def create_demographic_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Create categorical demographic groups for fairness analysis"""

    print("\n2. Creating demographic groups...")

    # Race/ethnicity groups (using tertiles)
    df["black_group"] = pd.qcut(
        df["pct_black"],
        q=3,
        labels=["Low", "Medium", "High"],
        duplicates="drop"
    )

    df["hispanic_group"] = pd.qcut(
        df["pct_hispanic"],
        q=3,
        labels=["Low", "Medium", "High"],
        duplicates="drop"
    )

    # Income groups (tertiles) - handle duplicate edges
    try:
        df["income_group"] = pd.qcut(
            df["median_household_income"],
            q=3,
            labels=["Low", "Medium", "High"],
            duplicates="drop"
        )
    except ValueError:
        # Fallback if qcut fails - create simple high/low split
        median_val = df["median_household_income"].median()
        df["income_group"] = df["median_household_income"].apply(
            lambda x: "High" if x >= median_val else "Low"
        )

    # Poverty groups (tertiles)
    try:
        df["poverty_group"] = pd.qcut(
            df["pct_poverty"],
            q=3,
            labels=["Low", "Medium", "High"],
            duplicates="drop"
        )
    except ValueError:
        median_val = df["pct_poverty"].median()
        df["poverty_group"] = df["pct_poverty"].apply(
            lambda x: "High" if x >= median_val else "Low"
        )

    # Housing vulnerability
    try:
        df["mobile_homes_group"] = pd.qcut(
            df["pct_mobile_homes"],
            q=3,
            labels=["Low", "Medium", "High"],
            duplicates="drop"
        )
    except ValueError:
        median_val = df["pct_mobile_homes"].median()
        df["mobile_homes_group"] = df["pct_mobile_homes"].apply(
            lambda x: "High" if x >= median_val else "Low"
        )


    # Combined vulnerability index (for intersectionality analysis)
    # High vulnerability = low income + high poverty + high minority
    df["vulnerability_index"] = (
        (df["median_household_income"] < df["median_household_income"].median()).astype(int) +
        (df["pct_poverty"] > df["pct_poverty"].median()).astype(int) +
        (df["pct_black"] > df["pct_black"].median()).astype(int) +
        (df["pct_hispanic"] > df["pct_hispanic"].median()).astype(int)
    )

    df["vulnerability_group"] = pd.cut(
        df["vulnerability_index"],
        bins=[-1, 0, 2, 4],
        labels=["Low Vulnerability", "Medium Vulnerability", "High Vulnerability"]
    )

    print(f"   Created {len(df['vulnerability_group'].unique())} vulnerability groups")

    return df


def compute_fairness_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute fairness metrics across demographic groups"""

    print("\n3. Computing fairness metrics...")

    metrics_list = []

    # Analyze each demographic attribute
    group_vars = [
        ("black_group", "Black Population %"),
        ("hispanic_group", "Hispanic Population %"),
        ("income_group", "Median Household Income"),
        ("poverty_group", "Poverty Rate"),
        ("mobile_homes_group", "Mobile Homes %"),
        ("vulnerability_group", "Overall Vulnerability"),
    ]

    for group_var, group_label in group_vars:
        if group_var not in df.columns:
            continue

        for group_val in df[group_var].dropna().unique():
            group_df = df[df[group_var] == group_val]

            if len(group_df) < 10:
                continue

            # Compute metrics
            metrics_list.append({
                "demographic_attribute": group_label,
                "group": str(group_val),
                "n_tracts": len(group_df),
                "mean_actual_claims": group_df[TARGET_RAW].mean(),
                "mean_predicted_claims": group_df["predicted_claims"].mean(),
                "mae": mean_absolute_error(group_df[TARGET_RAW], group_df["predicted_claims"]),
                "rmse": np.sqrt(mean_squared_error(group_df[TARGET_RAW], group_df["predicted_claims"])),
                "r2": r2_score(group_df[TARGET_RAW], group_df["predicted_claims"]),
                "mean_error": group_df["prediction_error"].mean(),
                "mean_abs_error": group_df["abs_error"].mean(),
                "median_error": group_df["prediction_error"].median(),
                "underprediction_rate": (group_df["prediction_error"] > 0).mean(),
                "overprediction_rate": (group_df["prediction_error"] < 0).mean(),
            })

    metrics_df = pd.DataFrame(metrics_list)

    return metrics_df


def compute_subgroup_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Compute performance metrics for intersectional subgroups"""

    print("\n4. Computing intersectional subgroup performance...")

    subgroup_list = []

    # Intersectional analysis: Income × Race
    for income_grp in df["income_group"].dropna().unique():
        for black_grp in df["black_group"].dropna().unique():
            subgroup_df = df[
                (df["income_group"] == income_grp) &
                (df["black_group"] == black_grp)
            ]

            if len(subgroup_df) < 5:
                continue

            subgroup_list.append({
                "subgroup_type": "Income × Black%",
                "income_group": str(income_grp),
                "race_group": str(black_grp),
                "n_tracts": len(subgroup_df),
                "mean_actual_claims": subgroup_df[TARGET_RAW].mean(),
                "mean_predicted_claims": subgroup_df["predicted_claims"].mean(),
                "mae": mean_absolute_error(subgroup_df[TARGET_RAW], subgroup_df["predicted_claims"]),
                "mean_error": subgroup_df["prediction_error"].mean(),
            })

    # Income × Hispanic
    for income_grp in df["income_group"].dropna().unique():
        for hisp_grp in df["hispanic_group"].dropna().unique():
            subgroup_df = df[
                (df["income_group"] == income_grp) &
                (df["hispanic_group"] == hisp_grp)
            ]

            if len(subgroup_df) < 5:
                continue

            subgroup_list.append({
                "subgroup_type": "Income × Hispanic%",
                "income_group": str(income_grp),
                "race_group": str(hisp_grp),
                "n_tracts": len(subgroup_df),
                "mean_actual_claims": subgroup_df[TARGET_RAW].mean(),
                "mean_predicted_claims": subgroup_df["predicted_claims"].mean(),
                "mae": mean_absolute_error(subgroup_df[TARGET_RAW], subgroup_df["predicted_claims"]),
                "mean_error": subgroup_df["prediction_error"].mean(),
            })

    subgroup_df = pd.DataFrame(subgroup_list)

    return subgroup_df


def plot_prediction_by_group(df: pd.DataFrame, output_path: Path) -> None:
    """Plot prediction distributions by demographic group"""

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    group_vars = [
        ("income_group", "Income Group"),
        ("poverty_group", "Poverty Group"),
        ("black_group", "Black Population %"),
        ("hispanic_group", "Hispanic Population %"),
        ("mobile_homes_group", "Mobile Homes %"),
        ("vulnerability_group", "Vulnerability Group"),
    ]

    for idx, (group_var, title) in enumerate(group_vars):
        if group_var not in df.columns:
            axes[idx].text(0.5, 0.5, f"Data not available", ha="center", va="center")
            axes[idx].set_title(title)
            continue

        group_df = df[[group_var, "predicted_claims", TARGET_RAW]].dropna()

        # Box plot
        group_df_melted = group_df.melt(
            id_vars=[group_var],
            value_vars=["predicted_claims", TARGET_RAW],
            var_name="Type",
            value_name="Claims"
        )

        sns.boxplot(
            data=group_df_melted,
            x=group_var,
            y="Claims",
            hue="Type",
            ax=axes[idx],
            showfliers=False,
        )

        axes[idx].set_title(title, fontsize=11)
        axes[idx].set_xlabel("")
        axes[idx].set_ylabel("FEMA Claims", fontsize=10)
        axes[idx].legend(["Predicted", "Actual"], fontsize=9)
        axes[idx].tick_params(axis='x', rotation=15)

    plt.suptitle("AURA Predictions by Demographic Group", fontsize=14, y=0.998)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_path}")


def plot_error_by_group(df: pd.DataFrame, output_path: Path) -> None:
    """Plot prediction errors by demographic group"""

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    group_vars = [
        ("income_group", "Income Group"),
        ("poverty_group", "Poverty Group"),
        ("black_group", "Black Population %"),
        ("hispanic_group", "Hispanic Population %"),
        ("mobile_homes_group", "Mobile Homes %"),
        ("vulnerability_group", "Vulnerability Group"),
    ]

    for idx, (group_var, title) in enumerate(group_vars):
        if group_var not in df.columns:
            axes[idx].text(0.5, 0.5, f"Data not available", ha="center", va="center")
            axes[idx].set_title(title)
            continue

        group_df = df[[group_var, "prediction_error"]].dropna()

        # Violin plot of errors
        sns.violinplot(
            data=group_df,
            x=group_var,
            y="prediction_error",
            ax=axes[idx],
            cut=0,
        )

        # Add horizontal line at zero
        axes[idx].axhline(0, color="red", linestyle="--", linewidth=1, alpha=0.7)

        axes[idx].set_title(title, fontsize=11)
        axes[idx].set_xlabel("")
        axes[idx].set_ylabel("Prediction Error\n(Actual - Predicted)", fontsize=10)
        axes[idx].tick_params(axis='x', rotation=15)

    plt.suptitle("Prediction Error Distribution by Demographic Group", fontsize=14, y=0.998)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_path}")


def plot_income_race_interaction(df: pd.DataFrame, output_path: Path) -> None:
    """Plot interaction between income and race"""

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Income × Black%
    if "income_group" in df.columns and "black_group" in df.columns:
        subgroup_df = df.groupby(["income_group", "black_group"]).agg({
            "prediction_error": "mean",
            "abs_error": "mean",
        }).reset_index()

        pivot_error = subgroup_df.pivot(
            index="black_group",
            columns="income_group",
            values="prediction_error"
        )

        sns.heatmap(
            pivot_error,
            annot=True,
            fmt=".1f",
            cmap="RdBu_r",
            center=0,
            ax=axes[0],
            cbar_kws={"label": "Mean Prediction Error"}
        )
        axes[0].set_title("Mean Error: Income × Black%", fontsize=12)
        axes[0].set_xlabel("Income Group", fontsize=11)
        axes[0].set_ylabel("Black Population %", fontsize=11)

    # Income × Hispanic%
    if "income_group" in df.columns and "hispanic_group" in df.columns:
        subgroup_df = df.groupby(["income_group", "hispanic_group"]).agg({
            "prediction_error": "mean",
            "abs_error": "mean",
        }).reset_index()

        pivot_error = subgroup_df.pivot(
            index="hispanic_group",
            columns="income_group",
            values="prediction_error"
        )

        sns.heatmap(
            pivot_error,
            annot=True,
            fmt=".1f",
            cmap="RdBu_r",
            center=0,
            ax=axes[1],
            cbar_kws={"label": "Mean Prediction Error"}
        )
        axes[1].set_title("Mean Error: Income × Hispanic%", fontsize=12)
        axes[1].set_xlabel("Income Group", fontsize=11)
        axes[1].set_ylabel("Hispanic Population %", fontsize=11)

    plt.suptitle("Intersectional Fairness Analysis", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_path}")


def main():
    """Run fairness diagnostics"""

    print("=" * 60)
    print("Fairness Diagnostics for AURA Model")
    print("=" * 60)

    # Load data and generate predictions
    df = load_aura_data()
    df = train_and_predict(df)

    # Create demographic groups
    df = create_demographic_groups(df)

    # Compute fairness metrics
    metrics_df = compute_fairness_metrics(df)
    subgroup_df = compute_subgroup_performance(df)

    # Save results
    print("\n5. Saving results...")
    metrics_path = RESULTS_DIR / "fairness_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"   Saved: {metrics_path}")

    subgroup_path = RESULTS_DIR / "fairness_subgroup_performance.csv"
    subgroup_df.to_csv(subgroup_path, index=False)
    print(f"   Saved: {subgroup_path}")

    # Generate plots
    print("\n6. Generating visualizations...")
    plot_prediction_by_group(df, FIGURES_DIR / "fairness_prediction_by_group.png")
    plot_error_by_group(df, FIGURES_DIR / "fairness_error_by_group.png")
    plot_income_race_interaction(df, FIGURES_DIR / "fairness_income_race_interaction.png")

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY: Fairness Diagnostics")
    print("=" * 60)

    # Check for significant disparities
    print("\nMean Absolute Error by Group:")
    for attr in metrics_df["demographic_attribute"].unique():
        attr_df = metrics_df[metrics_df["demographic_attribute"] == attr]
        print(f"\n{attr}:")
        print(attr_df[["group", "n_tracts", "mae", "mean_error"]].to_string(index=False))

    # Identify potential bias
    print("\n" + "=" * 60)
    print("Potential Bias Detection:")
    print("=" * 60)

    for attr in metrics_df["demographic_attribute"].unique():
        attr_df = metrics_df[metrics_df["demographic_attribute"] == attr]

        mae_values = attr_df["mae"].values
        error_values = attr_df["mean_error"].values

        # Check if MAE differs significantly across groups (>20% difference)
        mae_range = mae_values.max() - mae_values.min()
        mae_pct_diff = (mae_range / mae_values.mean()) * 100

        # Check for systematic over/under-prediction
        max_error = np.abs(error_values).max()

        print(f"\n{attr}:")
        print(f"  MAE variation: {mae_pct_diff:.1f}%")
        print(f"  Max systematic error: {max_error:.1f} claims")

        if mae_pct_diff > 20:
            print(f"  ⚠️  WARNING: Significant MAE variation across groups")

        if max_error > 50:
            print(f"  ⚠️  WARNING: Large systematic error in one or more groups")

    print("\n✓ Fairness diagnostics complete!")
    print(f"\nOutputs saved to:")
    print(f"  - {FIGURES_DIR}/")
    print(f"  - {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
