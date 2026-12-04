"""Unit tests for the Advertising Sales Prediction pipeline."""

from __future__ import annotations

from pathlib import Path

from src.sales_predictor import (
    CHANNEL_COLUMNS,
    load_advertising_dataset,
    predict_sales,
    train_and_evaluate_sales,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_load_advertising_dataset() -> None:
    df, info = load_advertising_dataset(PROJECT_ROOT / "data" / "Advertising.csv")

    assert info["clean_rows"] == 200
    assert "Unnamed: 0" in info["dropped_columns"]
    assert sum(info["missing_values"].values()) == 0
    for col in CHANNEL_COLUMNS + ["Sales"]:
        assert col in df.columns


def test_train_evaluate_and_marketing_impact() -> None:
    df, _ = load_advertising_dataset(PROJECT_ROOT / "data" / "Advertising.csv")
    result, _, _, _, _, _ = train_and_evaluate_sales(df=df, test_size=0.2, random_state=42)

    assert len(result.metrics_by_model) == 6
    best_metrics = result.metrics_by_model[result.best_model_name]
    assert best_metrics.test_r2 >= 0.90

    # TV and Radio should dominate Newspaper in marginal impact and permutation importance
    assert result.permutation_importance["TV"] > result.permutation_importance["Newspaper"]
    assert result.permutation_importance["Radio"] > result.permutation_importance["Newspaper"]
    assert result.marginal_lift_plus_10k["Radio"] > result.marginal_lift_plus_10k["Newspaper"]

    pred_low = predict_sales(result.best_model, 50.0, 10.0, 10.0)
    pred_high = predict_sales(result.best_model, 250.0, 40.0, 10.0)
    assert pred_high > pred_low > 0
