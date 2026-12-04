"""Core regression & marketing-impact pipeline for Sales Prediction (CodeAlpha Task 4)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import f_regression
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

CHANNEL_COLUMNS = ["TV", "Radio", "Newspaper"]
TARGET_COLUMN = "Sales"


@dataclass
class SalesModelMetrics:
    """Cross-validation and test evaluation metrics for a sales forecasting model."""

    name: str
    cv_mean_r2: float
    cv_std_r2: float
    cv_mean_rmse: float
    test_r2: float
    test_rmse: float
    test_mae: float
    test_mape_pct: float


@dataclass
class SalesEvaluationResult:
    """Aggregated model benchmarks, feature selection stats, and marketing impact simulation."""

    best_model_name: str
    best_model: Pipeline
    metrics_by_model: dict[str, SalesModelMetrics] = field(default_factory=dict)
    feature_selection: dict[str, dict[str, float]] = field(default_factory=dict)
    permutation_importance: dict[str, float] = field(default_factory=dict)
    ols_coefficients: dict[str, float] = field(default_factory=dict)
    marginal_lift_plus_10k: dict[str, float] = field(default_factory=dict)
    reallocation_simulation: dict[str, float] = field(default_factory=dict)
    train_size: int = 0
    test_size: int = 0


def load_advertising_dataset(csv_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load Advertising.csv, drop index artifacts, inspect data quality, and engineer totals."""
    raw = pd.read_csv(csv_path)
    dropped_cols = [c for c in raw.columns if c.startswith("Unnamed") or c.lower() == "id"]
    df = raw.drop(columns=dropped_cols).copy()

    missing = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # Outlier count via 1.5*IQR rule for diagnostics (kept in dataset for modeling)
    iqr_outliers: dict[str, int] = {}
    for col in CHANNEL_COLUMNS + [TARGET_COLUMN]:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        count = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
        iqr_outliers[col] = count

    # Engineered analysis columns (used for EDA / segment profiling, not leaked into channel inputs)
    df["Total_Spend"] = df[CHANNEL_COLUMNS].sum(axis=1)
    df["Spend_Segment"] = pd.qcut(df["Total_Spend"], q=3, labels=["Low Budget", "Medium Budget", "High Budget"])

    info = {
        "raw_rows": int(len(raw)),
        "dropped_columns": dropped_cols,
        "clean_rows": int(len(df)),
        "missing_values": missing,
        "duplicate_rows": duplicates,
        "iqr_outlier_counts": iqr_outliers,
        "correlations_with_sales": {
            col: round(float(df[col].corr(df[TARGET_COLUMN])), 4) for col in CHANNEL_COLUMNS + ["Total_Spend"]
        },
        "summary_by_budget_segment": df.groupby("Spend_Segment", observed=False)[CHANNEL_COLUMNS + [TARGET_COLUMN]]
        .mean()
        .round(2)
        .to_dict(orient="index"),
    }
    return df, info


def build_candidate_sales_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Build linear, regularized, polynomial-interaction, and tree-ensemble sales models."""
    return {
        "Linear Regression": Pipeline(
            [("scaler", StandardScaler()), ("reg", LinearRegression())]
        ),
        "Ridge Regression (alpha=1.0)": Pipeline(
            [("scaler", StandardScaler()), ("reg", Ridge(alpha=1.0, random_state=random_state))]
        ),
        "Lasso Regression (alpha=0.1)": Pipeline(
            [("scaler", StandardScaler()), ("reg", Lasso(alpha=0.1, random_state=random_state))]
        ),
        "Polynomial (Deg 2) + Ridge": Pipeline(
            [
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=1.0, random_state=random_state)),
            ]
        ),
        "Random Forest (200 trees)": Pipeline(
            [("reg", RandomForestRegressor(n_estimators=200, random_state=random_state, n_jobs=-1))]
        ),
        "Gradient Boosting (150 trees)": Pipeline(
            [
                (
                    "reg",
                    GradientBoostingRegressor(
                        n_estimators=150, learning_rate=0.05, max_depth=3, random_state=random_state
                    ),
                )
            ]
        ),
    }


def _simulate_marketing_impact(
    best_model: Pipeline,
    df: pd.DataFrame,
) -> tuple[dict[str, float], dict[str, float]]:
    """Estimate marginal sales lift from +$10k per channel and a zero-cost budget reallocation."""
    medians = df[CHANNEL_COLUMNS].median()
    baseline_df = pd.DataFrame([medians.to_dict()])
    baseline_sales = float(best_model.predict(baseline_df)[0])

    marginal_plus_10k: dict[str, float] = {}
    for ch in CHANNEL_COLUMNS:
        perturbed = baseline_df.copy()
        perturbed[ch] = perturbed[ch] + 10.0  # +$10k spend (dataset units are $1,000s)
        new_sales = float(best_model.predict(perturbed)[0])
        marginal_plus_10k[ch] = round(new_sales - baseline_sales, 4)

    # Reallocate Newspaper budget (from median ~25.75k down to 5.75k, moving $20k equally into TV and Radio)
    shift = min(20.0, float(medians["Newspaper"]) * 0.8)
    reallocated = baseline_df.copy()
    reallocated["Newspaper"] = reallocated["Newspaper"] - shift
    reallocated["TV"] = reallocated["TV"] + shift * 0.5
    reallocated["Radio"] = reallocated["Radio"] + shift * 0.5
    reallocated_sales = float(best_model.predict(reallocated)[0])

    reallocation_sim = {
        "baseline_median_sales_k_units": round(baseline_sales, 4),
        "reallocated_sales_k_units": round(reallocated_sales, 4),
        "budget_shifted_from_newspaper_k_usd": round(shift, 2),
        "projected_sales_gain_k_units": round(reallocated_sales - baseline_sales, 4),
    }
    return marginal_plus_10k, reallocation_sim


def train_and_evaluate_sales(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    cv_folds: int = 5,
) -> tuple[SalesEvaluationResult, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, np.ndarray]:
    """Train, cross-validate, benchmark, and interpret advertising sales models."""
    X = df[CHANNEL_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Univariate F-test feature selection statistics on training set
    f_vals, p_vals = f_regression(X_train, y_train)
    feature_selection = {
        col: {"f_statistic": round(float(f), 3), "p_value": float(f"{p:.3e}")}
        for col, f, p in zip(CHANNEL_COLUMNS, f_vals, p_vals)
    }

    # Unscaled linear regression coefficients (thousands of units sold per $1k spend)
    ols = LinearRegression().fit(X_train, y_train)
    ols_coefficients = {"intercept": round(float(ols.intercept_), 4)}
    for col, coef in zip(CHANNEL_COLUMNS, ols.coef_):
        ols_coefficients[col] = round(float(coef), 4)

    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    models = build_candidate_sales_models(random_state=random_state)

    metrics_by_model: dict[str, SalesModelMetrics] = {}
    fitted_models: dict[str, Pipeline] = {}
    preds_by_model: dict[str, np.ndarray] = {}

    for name, pipeline in models.items():
        cv_r2 = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="r2")
        cv_neg_rmse = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error"
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        metrics_by_model[name] = SalesModelMetrics(
            name=name,
            cv_mean_r2=float(np.mean(cv_r2)),
            cv_std_r2=float(np.std(cv_r2)),
            cv_mean_rmse=float(-np.mean(cv_neg_rmse)),
            test_r2=float(r2_score(y_test, y_pred)),
            test_rmse=float(root_mean_squared_error(y_test, y_pred)),
            test_mae=float(mean_absolute_error(y_test, y_pred)),
            test_mape_pct=float(mean_absolute_percentage_error(y_test, y_pred) * 100.0),
        )
        fitted_models[name] = pipeline
        preds_by_model[name] = y_pred

    best_name = max(
        metrics_by_model.keys(),
        key=lambda n: (
            metrics_by_model[n].test_r2,
            -metrics_by_model[n].test_rmse,
            metrics_by_model[n].cv_mean_r2,
        ),
    )
    best_model = fitted_models[best_name]

    perm = permutation_importance(
        best_model, X_test, y_test, n_repeats=30, random_state=random_state, scoring="r2"
    )
    perm_imp = {
        col: round(float(val), 4)
        for col, val in sorted(
            zip(CHANNEL_COLUMNS, perm.importances_mean),
            key=lambda item: item[1],
            reverse=True,
        )
    }

    marginal_lift, reallocation = _simulate_marketing_impact(best_model, df)

    result = SalesEvaluationResult(
        best_model_name=best_name,
        best_model=best_model,
        metrics_by_model=metrics_by_model,
        feature_selection=feature_selection,
        permutation_importance=perm_imp,
        ols_coefficients=ols_coefficients,
        marginal_lift_plus_10k=marginal_lift,
        reallocation_simulation=reallocation,
        train_size=int(len(X_train)),
        test_size=int(len(X_test)),
    )
    return result, X_train, X_test, y_train, y_test, preds_by_model[best_name]


def generate_sales_plots(
    df: pd.DataFrame,
    result: SalesEvaluationResult,
    y_test: pd.Series,
    y_pred_best: np.ndarray,
    output_dir: Path,
) -> list[Path]:
    """Generate EDA, model benchmark, actual-vs-predicted, and advertising impact charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved: list[Path] = []

    # 1. EDA: Channel vs Sales + Correlation Heatmap
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    colors = {"TV": "#4c72b0", "Radio": "#55a868", "Newspaper": "#c44e52"}
    for ax, col in zip([axes[0, 0], axes[0, 1], axes[1, 0]], CHANNEL_COLUMNS):
        sns.regplot(
            data=df,
            x=col,
            y=TARGET_COLUMN,
            scatter_kws={"alpha": 0.7, "s": 40, "color": colors[col]},
            line_kws={"color": "black", "lw": 1.8},
            ax=ax,
        )
        r_val = df[col].corr(df[TARGET_COLUMN])
        ax.set_title(f"{col} Spend vs. Sales (r = {r_val:.3f})")
        ax.set_xlabel(f"{col} Spend ($1,000s)")
        ax.set_ylabel("Sales (1,000s units)")

    corr = df[CHANNEL_COLUMNS + ["Total_Spend", TARGET_COLUMN]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="YlGnBu", ax=axes[1, 1])
    axes[1, 1].set_title("Advertising Channels & Sales Correlation")
    fig.suptitle("Advertising Spend vs. Product Sales — EDA", fontsize=14, y=0.99)
    fig.tight_layout()
    eda_path = output_dir / "eda_channel_relationships.png"
    fig.savefig(eda_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(eda_path)

    # 2. Model Comparison
    names = list(result.metrics_by_model.keys())
    test_r2 = [result.metrics_by_model[n].test_r2 for n in names]
    test_rmse = [result.metrics_by_model[n].test_rmse for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    y_pos = np.arange(len(names))

    bars_r2 = axes[0].barh(y_pos, test_r2, color="#4c72b0")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(names)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.75, 1.06)
    axes[0].set_xlabel("Test R² Score (Higher is Better)")
    axes[0].set_title("Sales Models — Test R²")
    for bar in bars_r2:
        w = bar.get_width()
        axes[0].text(w + 0.006, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=9)

    bars_rmse = axes[1].barh(y_pos, test_rmse, color="#dd8452")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([])
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, max(test_rmse) * 1.25)
    axes[1].set_xlabel("Test RMSE (1,000s units, Lower is Better)")
    axes[1].set_title("Sales Models — Test RMSE")
    for bar in bars_rmse:
        w = bar.get_width()
        axes[1].text(w + 0.03, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=9)

    fig.tight_layout()
    cmp_path = output_dir / "model_comparison.png"
    fig.savefig(cmp_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(cmp_path)

    # 3. Actual vs Predicted & Residuals
    best_m = result.metrics_by_model[result.best_model_name]
    residuals = y_test.to_numpy() - y_pred_best
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(y_test, y_pred_best, alpha=0.85, edgecolor="k", s=55, color="#55a868")
    lo, hi = min(float(y_test.min()), float(np.min(y_pred_best))) * 0.9, max(float(y_test.max()), float(np.max(y_pred_best))) * 1.05
    axes[0].plot([lo, hi], [lo, hi], "r--", lw=1.8, label="Ideal Fit (y = x)")
    axes[0].set_xlabel("Actual Sales (1,000s units)")
    axes[0].set_ylabel("Predicted Sales (1,000s units)")
    axes[0].set_title(
        f"Actual vs. Predicted — {result.best_model_name}\n"
        f"(Test R² = {best_m.test_r2:.4f}, RMSE = {best_m.test_rmse:.3f})"
    )
    axes[0].legend()

    axes[1].scatter(y_pred_best, residuals, alpha=0.85, edgecolor="k", s=50, color="#4c72b0")
    axes[1].axhline(0.0, color="red", linestyle="--", lw=1.5)
    axes[1].set_xlabel("Predicted Sales (1,000s units)")
    axes[1].set_ylabel("Residual (Actual - Predicted)")
    axes[1].set_title("Residuals vs. Predicted Sales")

    fig.tight_layout()
    pred_path = output_dir / "actual_vs_predicted.png"
    fig.savefig(pred_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(pred_path)

    # 4. Advertising Impact & Marginal Sensitivity Curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    imp_items = list(result.permutation_importance.items())
    ch_names = [k for k, _ in imp_items]
    ch_vals = [v for _, v in imp_items]
    bars = axes[0].bar(ch_names, ch_vals, color=[colors[c] for c in ch_names])
    axes[0].set_ylabel("Mean R² Decrease on Permutation")
    axes[0].set_title(f"Channel Importance — {result.best_model_name}")
    axes[0].set_ylim(0, max(ch_vals) * 1.18 if max(ch_vals) > 0 else 1.0)
    for bar in bars:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, max(h, 0) + 0.02, f"{h:.3f}", ha="center", fontsize=9.5)

    medians = df[CHANNEL_COLUMNS].median()
    for ch in CHANNEL_COLUMNS:
        grid = np.linspace(float(df[ch].min()), float(df[ch].max()), 60)
        sim_df = pd.DataFrame([medians.to_dict()] * len(grid))
        sim_df[ch] = grid
        pred_curve = result.best_model.predict(sim_df)
        axes[1].plot(grid, pred_curve, label=f"Vary {ch} (others at median)", lw=2.3, color=colors[ch])
    axes[1].set_xlabel("Channel Advertising Spend ($1,000s)")
    axes[1].set_ylabel("Predicted Sales (1,000s units)")
    axes[1].set_title("Sensitivity: Predicted Sales by Channel Spend")
    axes[1].legend()

    fig.tight_layout()
    impact_path = output_dir / "advertising_impact_analysis.png"
    fig.savefig(impact_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(impact_path)

    return saved


def predict_sales(
    model: Pipeline,
    tv_spend: float,
    radio_spend: float,
    newspaper_spend: float,
) -> float:
    """Forecast product sales (in thousands of units) from channel ad budgets ($1,000s)."""
    sample = pd.DataFrame(
        [{"TV": float(tv_spend), "Radio": float(radio_spend), "Newspaper": float(newspaper_spend)}]
    )
    return round(max(float(model.predict(sample)[0]), 0.0), 4)


def save_sales_summary(
    data_info: dict[str, Any],
    result: SalesEvaluationResult,
    output_path: Path,
) -> None:
    """Persist structured EDA, feature selection, model benchmarks, and impact simulation."""
    payload = {
        "dataset": data_info,
        "split": {"train_size": result.train_size, "test_size": result.test_size},
        "feature_selection_f_test": result.feature_selection,
        "ols_coefficients": result.ols_coefficients,
        "best_model": result.best_model_name,
        "models": {
            name: {
                "cv_mean_r2": round(m.cv_mean_r2, 4),
                "cv_std_r2": round(m.cv_std_r2, 4),
                "cv_mean_rmse": round(m.cv_mean_rmse, 4),
                "test_r2": round(m.test_r2, 4),
                "test_rmse": round(m.test_rmse, 4),
                "test_mae": round(m.test_mae, 4),
                "test_mape_pct": round(m.test_mape_pct, 2),
            }
            for name, m in result.metrics_by_model.items()
        },
        "permutation_importance": result.permutation_importance,
        "marginal_sales_lift_per_plus_10k_spend": result.marginal_lift_plus_10k,
        "budget_reallocation_simulation": result.reallocation_simulation,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
