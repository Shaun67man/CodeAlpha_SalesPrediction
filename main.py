"""CLI runner for Sales Prediction (CodeAlpha Task 4)."""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle

from src.sales_predictor import (
    generate_sales_plots,
    load_advertising_dataset,
    predict_sales,
    save_sales_summary,
    train_and_evaluate_sales,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train, evaluate, and analyze advertising-driven Sales Prediction models."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Path to Advertising.csv (defaults to data/Advertising.csv).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data held out for testing (default: 0.2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    csv_path = args.csv if args.csv is not None else project_root / "data" / "Advertising.csv"
    output_dir = project_root / "outputs"

    df, data_info = load_advertising_dataset(csv_path)
    print("=== Sales Prediction Using Python (CodeAlpha Task 4) ===")
    print(
        f"Rows: {data_info['clean_rows']} | Dropped index cols: {data_info['dropped_columns']} | "
        f"Missing: {sum(data_info['missing_values'].values())}"
    )
    print("Correlations with Sales:", data_info["correlations_with_sales"])

    result, _, _, _, y_test, y_pred_best = train_and_evaluate_sales(
        df=df, test_size=args.test_size, random_state=args.seed
    )

    print(f"\nSplit -> Train: {result.train_size} | Test: {result.test_size}")
    print("F-test Feature Selection (Train):", result.feature_selection)
    print("OLS Coefficients (units/1k$):", result.ols_coefficients)

    print("\n--- Regression Model Comparison ---")
    header = f"{'Model':<32} | {'CV R2':<16} | {'Test R2':<8} | {'Test RMSE':<9} | {'Test MAE':<8}"
    print(header)
    print("-" * len(header))
    for name, m in result.metrics_by_model.items():
        cv_str = f"{m.cv_mean_r2:.4f} ± {m.cv_std_r2:.4f}"
        print(
            f"{name:<32} | {cv_str:<16} | {m.test_r2:<8.4f} | "
            f"{m.test_rmse:<9.4f} | {m.test_mae:<8.4f}"
        )

    print(f"\nSelected Best Model: {result.best_model_name}")
    print("Permutation Importance:", result.permutation_importance)
    print("Marginal Sales Lift (+$10k spend from median):", result.marginal_lift_plus_10k)
    print("Budget Reallocation Simulation:", result.reallocation_simulation)

    plots = generate_sales_plots(
        df=df,
        result=result,
        y_test=y_test,
        y_pred_best=y_pred_best,
        output_dir=output_dir,
    )
    save_sales_summary(data_info, result, output_dir / "metrics_summary.json")

    model_path = output_dir / "best_model.pkl"
    with model_path.open("wb") as f:
        pickle.dump(result.best_model, f)

    print("\nSaved artifacts:")
    for p in plots + [output_dir / "metrics_summary.json", model_path]:
        print(f"  - {p.relative_to(project_root)}")

    print("\n--- Sample Forecasts ---")
    for tv, radio, news in [(150.0, 25.0, 20.0), (250.0, 40.0, 5.0), (50.0, 10.0, 40.0)]:
        forecast = predict_sales(result.best_model, tv, radio, news)
        print(f"  Budget (TV=${tv}k, Radio=${radio}k, Newspaper=${news}k) -> {forecast:.2f}k units")


if __name__ == "__main__":
    main()
